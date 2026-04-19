package mlxrunner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/x/imagegen"
	"github.com/ollama/ollama/x/imagegen/manifest"
	"github.com/ollama/ollama/x/mlxrunner/kvplan"
)

// Client wraps an MLX runner subprocess to implement llm.LlamaServer for LLM models.
type Client struct {
	port          int
	modelName     string
	numCtx        int // load-time cap; 0 means use model max
	contextLength atomic.Int64
	memory        atomic.Uint64
	done          chan struct{}
	doneErr       error // valid after done is closed
	client        *http.Client
	status        *statusWriter
	mu            sync.Mutex
	cmd           *exec.Cmd
}

// statusWriter captures the last stderr line from the subprocess while
// forwarding all output to os.Stderr. Lines longer than maxStatusLen are
// truncated to the first maxStatusLen bytes.
type statusWriter struct {
	lastErrMsg string
	buf        []byte
	discarding bool
	mu         sync.Mutex
	out        *os.File
}

const maxStatusLen = 256

func (w *statusWriter) Write(b []byte) (int, error) {
	n, err := w.out.Write(b)

	w.mu.Lock()
	defer w.mu.Unlock()

	w.buf = append(w.buf, b...)
	for {
		i := bytes.IndexByte(w.buf, '\n')
		if i < 0 {
			break
		}
		if !w.discarding {
			line := bytes.TrimSpace(w.buf[:i])
			if len(line) > 0 {
				if len(line) > maxStatusLen {
					line = line[:maxStatusLen]
				}
				w.lastErrMsg = string(line)
			}
		}
		w.buf = w.buf[i+1:]
		w.discarding = false
	}
	// if the buffer grows past maxStatusLen without a newline, keep the front
	if len(w.buf) > maxStatusLen {
		if !w.discarding {
			w.lastErrMsg = string(bytes.TrimSpace(w.buf[:maxStatusLen]))
			w.discarding = true
		}
		w.buf = w.buf[:0]
	}

	return n, err
}

func (w *statusWriter) getLastErr() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.lastErrMsg
}

// NewClient prepares a new MLX runner client for LLM models.
// The subprocess is not started until Load() is called. numCtx, when > 0,
// is forwarded to the subprocess as --num-ctx and used to cap the runner's
// context length (and thus the lazy KV cache growth) to min(model max, numCtx).
func NewClient(modelName string, numCtx int) (*Client, error) {
	if err := imagegen.CheckPlatformSupport(); err != nil {
		return nil, err
	}

	c := &Client{
		modelName: modelName,
		numCtx:    numCtx,
		done:      make(chan struct{}),
		client:    http.DefaultClient,
	}

	modelManifest, err := manifest.LoadManifest(modelName)
	if err != nil {
		return nil, err
	}
	mem := uint64(modelManifest.TotalTensorSize())
	if kv := estimateKVCacheBytes(modelManifest, numCtx); kv > 0 {
		mem += kv
		slog.Debug("mlx kv cache estimate", "model", modelName, "num_ctx", numCtx, "kv_bytes", kv)
	}
	c.memory.Store(mem)

	return c, nil
}

// estimateKVCacheBytes returns a best-effort estimate of the KV cache
// footprint at the configured context length. It returns 0 when config.json
// is missing or lacks the required fields, so the fit check degrades to
// the weights-only estimate.
func estimateKVCacheBytes(m *manifest.ModelManifest, numCtx int) uint64 {
	data, err := m.ReadConfig("config.json")
	if err != nil {
		return 0
	}
	return estimateKVCacheBytesFromConfig(data, numCtx)
}

// estimateKVCacheBytesFromConfig parses a HuggingFace-style config.json
// blob and returns the steady-state KV cache footprint at numCtx.
//
// Mirrors the per-layer allocation logic in x/models/gemma3 and gemma4:
// shared layers (gemma4 num_kv_shared_layers) own no cache, sliding-window
// layers allocate a RotatingKVCache of min(sliding_window, numCtx) tokens,
// and full-attention layers allocate a KVCache that grows up to numCtx.
//
// Element size is taken from torch_dtype (bf16/fp16 default → 2 bytes).
// The Go MLX runner does not yet implement mlx-lm's QuantizedKVCache, so
// kv-bits style quantisation is not modelled here; if/when it is wired up,
// kvDtypeBytes should consult that flag too. The result also under-counts
// by Metal's per-buffer 16 KiB page padding (under 2 MiB on typical
// configs), which is acceptable for a fit-check estimate.
//
// Returns 0 when the config lacks the dimensions needed to compute a
// number, so callers fall back to the weights-only estimate.
func estimateKVCacheBytesFromConfig(data []byte, numCtx int) uint64 {
	type fields struct {
		NumHiddenLayers       int      `json:"num_hidden_layers"`
		NumAttentionHeads     int      `json:"num_attention_heads"`
		NumKeyValueHeads      int      `json:"num_key_value_heads"`
		HeadDim               int      `json:"head_dim"`
		HiddenSize            int      `json:"hidden_size"`
		MaxPositionEmbeddings int      `json:"max_position_embeddings"`
		SlidingWindow         int      `json:"sliding_window"`
		SlidingWindowPattern  int      `json:"sliding_window_pattern"`
		LayerTypes            []string `json:"layer_types"`
		NumKVSharedLayers     int      `json:"num_kv_shared_layers"`
		TorchDtype            string   `json:"torch_dtype"`

		// qwen3.5 hybrid (gated-delta-net linear attention): layers
		// marked "linear_attention" allocate a fixed RecurrentCache
		// instead of a context-scaling KVCache. See
		// x/models/qwen3_5.NewCaches and kvplan.RecurrentStateBytes.
		FullAttentionInterval int `json:"full_attention_interval"`
		LinearNumKeyHeads     int `json:"linear_num_key_heads"`
		LinearNumValueHeads   int `json:"linear_num_value_heads"`
		LinearKeyHeadDim      int `json:"linear_key_head_dim"`
		LinearValueHeadDim    int `json:"linear_value_head_dim"`
		LinearConvKernelDim   int `json:"linear_conv_kernel_dim"`
	}
	var raw struct {
		fields
		TextConfig *fields `json:"text_config"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return 0
	}

	f := raw.fields
	if raw.TextConfig != nil && raw.TextConfig.NumHiddenLayers > 0 {
		tf := *raw.TextConfig
		if tf.TorchDtype == "" {
			tf.TorchDtype = f.TorchDtype
		}
		f = tf
	}

	if f.NumKeyValueHeads == 0 {
		f.NumKeyValueHeads = f.NumAttentionHeads
	}
	if f.HeadDim == 0 && f.NumAttentionHeads > 0 {
		f.HeadDim = f.HiddenSize / f.NumAttentionHeads
	}
	if f.NumHiddenLayers == 0 || f.NumKeyValueHeads == 0 || f.HeadDim == 0 {
		return 0
	}

	ctx := numCtx
	if ctx <= 0 || (f.MaxPositionEmbeddings > 0 && ctx > f.MaxPositionEmbeddings) {
		ctx = f.MaxPositionEmbeddings
	}
	if ctx <= 0 {
		return 0
	}

	// RotatingKVCache size, capped by ctx. SlidingWindow == 0 means the
	// model code allocates a plain KVCache for every layer regardless of
	// layer_types, so treat that as "no sliding".
	sw := f.SlidingWindow
	if sw > 0 && ctx < sw {
		sw = ctx
	}

	dtype := kvDtypeBytes(f.TorchDtype)
	perToken := uint64(2) * uint64(f.NumKeyValueHeads) * uint64(f.HeadDim) * dtype
	donors, _ := kvplan.KVShareMap(f.LayerTypes, int32(f.NumHiddenLayers), int32(f.NumKVSharedLayers))

	// Only treat layers as linear/recurrent if the config carries all the
	// gated-delta-net dimensions; otherwise fall back to counting every
	// non-sliding layer as full attention (the pre-hybrid behaviour) so
	// unknown architectures stay on the conservative side.
	hasLinearConfig := f.LinearNumKeyHeads > 0 && f.LinearNumValueHeads > 0 &&
		f.LinearKeyHeadDim > 0 && f.LinearValueHeadDim > 0 && f.LinearConvKernelDim > 1
	var recurrentPerLayer uint64
	if hasLinearConfig {
		recurrentPerLayer = kvplan.RecurrentStateBytes(
			int32(f.LinearNumKeyHeads), int32(f.LinearNumValueHeads),
			int32(f.LinearKeyHeadDim), int32(f.LinearValueHeadDim),
			int32(f.LinearConvKernelDim), dtype,
		)
	}

	var total uint64
	for i := int32(0); i < int32(f.NumHiddenLayers); i++ {
		if _, shared := donors[i]; shared {
			continue
		}
		if hasLinearConfig && kvplan.IsLayerLinear(i, int32(f.NumHiddenLayers), int32(f.FullAttentionInterval), f.LayerTypes) {
			total += recurrentPerLayer
			continue
		}
		if sw > 0 && kvplan.IsLayerSliding(i, f.LayerTypes, int32(f.SlidingWindowPattern)) {
			total += perToken * uint64(sw)
		} else {
			total += perToken * uint64(ctx)
		}
	}
	return total
}

// kvDtypeBytes maps a HuggingFace torch_dtype string to bytes-per-element
// for the projected K/V tensors the runner caches. Mirrors the cache-type
// vocabulary in fs/ggml.kvCacheBytesPerElement (kept in sync deliberately
// rather than imported, to avoid coupling the MLX path to the GGML path).
//
// QuantizedKVCache (mlx-lm --kv-bits) is not yet supported by the Go
// runner; route any future flag through here to keep the estimator honest.
func kvDtypeBytes(torchDtype string) uint64 {
	switch strings.ToLower(strings.TrimSpace(torchDtype)) {
	case "float32", "fp32", "f32":
		return 4
	case "float16", "fp16", "f16", "bfloat16", "bf16", "":
		return 2
	default:
		return 2
	}
}

// WaitUntilRunning waits for the subprocess to be ready.
func (c *Client) WaitUntilRunning(ctx context.Context) error {
	timeout := time.After(2 * time.Minute)
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-c.done:
			if msg := c.status.getLastErr(); msg != "" {
				return fmt.Errorf("mlx runner failed: %s (exit: %v)", msg, c.doneErr)
			}
			return fmt.Errorf("mlx runner exited unexpectedly: %w", c.doneErr)
		case <-timeout:
			if msg := c.status.getLastErr(); msg != "" {
				return fmt.Errorf("timeout waiting for mlx runner: %s", msg)
			}
			return errors.New("timeout waiting for mlx runner to start")
		case <-ticker.C:
			if err := c.Ping(ctx); err == nil {
				slog.Info("mlx runner is ready", "port", c.port)
				return nil
			}
		}
	}
}

// completionRequest is a properly-tagged version of llm.CompletionRequest for JSON serialization.
type completionRequest struct {
	Prompt  string          `json:"prompt"`
	Options *completionOpts `json:"options,omitempty"`
}

type completionOpts struct {
	Temperature     float32 `json:"temperature,omitempty"`
	TopP            float32 `json:"top_p,omitempty"`
	MinP            float32 `json:"min_p,omitempty"`
	TopK            int     `json:"top_k,omitempty"`
	RepeatLastN     int     `json:"repeat_last_n,omitempty"`
	PresencePenalty float32 `json:"presence_penalty,omitempty"`
	NumPredict      int     `json:"num_predict,omitempty"`
	NumCtx          int     `json:"num_ctx,omitempty"`
}

type CompletionResponse struct {
	Content    string
	Done       bool
	DoneReason int

	PromptEvalCount    int
	PromptEvalDuration time.Duration
	EvalCount          int
	EvalDuration       time.Duration

	Error *api.StatusError
}

// Close terminates the subprocess.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.cmd != nil && c.cmd.Process != nil {
		slog.Info("stopping mlx runner subprocess", "pid", c.cmd.Process.Pid)
		c.cmd.Process.Signal(os.Interrupt)

		select {
		case <-c.done:
		case <-time.After(5 * time.Second):
			c.cmd.Process.Kill()
		}
		c.cmd = nil
	}
	return nil
}

// Completion implements llm.LlamaServer.
func (c *Client) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	creq := completionRequest{
		Prompt: req.Prompt,
	}
	if req.Options != nil {
		creq.Options = &completionOpts{
			Temperature:     req.Options.Temperature,
			TopP:            req.Options.TopP,
			MinP:            req.Options.MinP,
			TopK:            req.Options.TopK,
			RepeatLastN:     req.Options.RepeatLastN,
			PresencePenalty: req.Options.PresencePenalty,
			NumPredict:      req.Options.NumPredict,
			NumCtx:          req.Options.NumCtx,
		}
	}

	body, err := json.Marshal(creq)
	if err != nil {
		return err
	}

	httpURL := fmt.Sprintf("http://127.0.0.1:%d/completion", c.port)
	httpReq, err := http.NewRequestWithContext(ctx, "POST", httpURL, strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		if errMsg := c.status.getLastErr(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("%s", strings.TrimSpace(string(respBody)))
	}

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		var raw CompletionResponse
		if err := json.Unmarshal(scanner.Bytes(), &raw); err != nil {
			slog.Debug("mlx response parse error", "error", err, "line", string(scanner.Bytes()))
			continue
		}

		if raw.Error != nil {
			return *raw.Error
		}

		cresp := llm.CompletionResponse{
			Content:            raw.Content,
			Done:               raw.Done,
			DoneReason:         llm.DoneReason(raw.DoneReason),
			PromptEvalCount:    raw.PromptEvalCount,
			PromptEvalDuration: raw.PromptEvalDuration,
			EvalCount:          raw.EvalCount,
			EvalDuration:       raw.EvalDuration,
		}

		fn(cresp)
		if cresp.Done {
			return nil
		}
	}

	if err := scanner.Err(); err != nil {
		if errMsg := c.status.getLastErr(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	return nil
}

func (c *Client) ContextLength() int {
	return int(c.contextLength.Load())
}

// Detokenize implements llm.LlamaServer.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (string, error) {
	return "", errors.New("not supported")
}

// Embedding implements llm.LlamaServer.
func (c *Client) Embedding(ctx context.Context, input string) ([]float32, int, error) {
	return nil, 0, errors.New("not supported")
}

// GetDeviceInfos implements llm.LlamaServer.
func (c *Client) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	return nil
}

// GetPort implements llm.LlamaServer.
func (c *Client) GetPort() int {
	return c.port
}

// HasExited implements llm.LlamaServer.
func (c *Client) HasExited() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// Load checks whether the model fits in GPU memory and starts the subprocess.
func (c *Client) Load(ctx context.Context, _ ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if len(gpus) > 0 {
		modelSize := c.memory.Load()
		// We currently only use the first GPU with MLX
		available := gpus[0].FreeMemory
		overhead := gpus[0].MinimumMemory() + envconfig.GpuOverhead()
		if available > overhead {
			available -= overhead
		} else {
			available = 0
		}

		if modelSize > available {
			if requireFull {
				return nil, llm.ErrLoadRequiredFull
			}
			return nil, fmt.Errorf("model requires %s but only %s are available (after %s overhead)", format.HumanBytes2(modelSize), format.HumanBytes2(available), format.HumanBytes2(overhead))
		}
	}

	// Find a free port
	port := 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		if l, err := net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		port = rand.Intn(65535-49152) + 49152
	}
	c.port = port

	// Get the current executable path
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("unable to lookup executable path: %w", err)
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	// Spawn subprocess: ollama runner --mlx-engine --model <name> --port <port> [--num-ctx <n>]
	cmdArgs := []string{"runner", "--mlx-engine", "--model", c.modelName, "--port", strconv.Itoa(port)}
	if c.numCtx > 0 {
		cmdArgs = append(cmdArgs, "--num-ctx", strconv.Itoa(c.numCtx))
	}
	cmd := exec.Command(exe, cmdArgs...)
	cmd.Env = os.Environ()

	// Set library path environment variable for MLX libraries
	// Linux: LD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := []string{ml.LibOllamaPath}
		if mlxDirs, err := filepath.Glob(filepath.Join(ml.LibOllamaPath, "mlx_*")); err == nil {
			libraryPaths = append(libraryPaths, mlxDirs...)
		}

		if existingPath, ok := os.LookupEnv(libPathEnvVar); ok {
			libraryPaths = append(libraryPaths, filepath.SplitList(existingPath)...)
		}

		pathEnvVal := strings.Join(libraryPaths, string(filepath.ListSeparator))

		found := false
		for i := range cmd.Env {
			envName := cmd.Env[i]
			if runtime.GOOS == "windows" {
				envName = strings.ToUpper(envName)
			}
			if strings.HasPrefix(envName, libPathEnvVar+"=") {
				cmd.Env[i] = libPathEnvVar + "=" + pathEnvVal
				found = true
				break
			}
		}
		if !found {
			cmd.Env = append(cmd.Env, libPathEnvVar+"="+pathEnvVal)
		}
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if mlxDirs, err := filepath.Glob(filepath.Join(ml.LibOllamaPath, "mlx_cuda_*")); err == nil {
		for _, d := range mlxDirs {
			if _, err := os.Stat(filepath.Join(d, "include")); err == nil {
				setEnv(cmd, "CUDA_PATH", d)
				setEnv(cmd, "CUDA_HOME", d)
				slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", d)
				break
			}
		}
	}

	c.cmd = cmd

	// Forward subprocess stdout/stderr to server logs
	stdout, _ := cmd.StdoutPipe()
	stderr, _ := cmd.StderrPipe()
	status := &statusWriter{out: os.Stderr}
	c.status = status
	go func() {
		io.Copy(os.Stderr, stdout) //nolint:errcheck
	}()
	go func() {
		io.Copy(status, stderr) //nolint:errcheck
	}()

	slog.Info("starting mlx runner subprocess", "model", c.modelName, "port", c.port)
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start mlx runner: %w", err)
	}

	// Reap subprocess when it exits
	go func() {
		c.doneErr = cmd.Wait()
		close(c.done)
	}()

	return nil, nil
}

// ModelPath implements llm.LlamaServer.
func (c *Client) ModelPath() string {
	return c.modelName
}

// Pid implements llm.LlamaServer.
func (c *Client) Pid() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		return c.cmd.Process.Pid
	}
	return -1
}

type statusResponse struct {
	Status        int
	Progress      int
	ContextLength int
	Memory        uint64
}

// Ping implements llm.LlamaServer.
func (c *Client) Ping(ctx context.Context) error {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/status", c.port)
	req, err := http.NewRequestWithContext(ctx, "GET", reqURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health check failed: %d", resp.StatusCode)
	}

	var status statusResponse
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return err
	}

	c.contextLength.Store(int64(status.ContextLength))
	c.memory.Store(status.Memory)

	return nil
}

// Tokenize implements llm.LlamaServer.
func (c *Client) Tokenize(ctx context.Context, content string) ([]int, error) {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/tokenize", c.port)
	req, err := http.NewRequestWithContext(ctx, "POST", reqURL, strings.NewReader(content))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "text/plain")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	var tokens []int
	if err := json.NewDecoder(resp.Body).Decode(&tokens); err != nil {
		return nil, err
	}

	return tokens, nil
}

func (c *Client) currentMemory() uint64 {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c.Ping(ctx) //nolint:errcheck
	return c.memory.Load()
}

// MemorySize implements llm.LlamaServer.
func (c *Client) MemorySize() (total, vram uint64) {
	mem := c.currentMemory()
	return mem, mem
}

// VRAMByGPU implements llm.LlamaServer.
func (c *Client) VRAMByGPU(id ml.DeviceID) uint64 {
	return c.currentMemory()
}

var _ llm.LlamaServer = (*Client)(nil)

// setEnv sets or replaces an environment variable in cmd.Env.
func setEnv(cmd *exec.Cmd, key, value string) {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range cmd.Env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			cmd.Env[i] = entry
			return
		}
	}
	cmd.Env = append(cmd.Env, entry)
}
