//! Rockchip's RKLLM runtime: the six functions of it this needs.
//!
//! **`dlopen`, not link**, for the reason `duck-detect` gives for the vision runtime: the library
//! is a vendor blob that is on the board and nowhere else.
//!
//! The C API is `rkllm.h` in Rockchip's `rknn-llm` repository; this follows release v1.3.1. The
//! structs below are that header's, field for field, and **their layout is the ABI**: a
//! mismatch is not an error but a model path read from the wrong offset. Their sizes are checked
//! in a test against the sizes the header gives on a 64-bit target.
//!
//! How a run goes: `rkllm_run` blocks until the reply is complete and calls back once for every
//! token on the way, with the token's text. The last call carries the runtime's own timings.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

/// Where the runtime is, in the order worth trying. The first is where Dukki's
/// `setup-llm.sh` puts it.
pub const CANDIDATES: [&str; 4] = [
    "/opt/robot/llm/lib/librkllmrt.so",
    "librkllmrt.so",
    "/usr/lib/librkllmrt.so",
    "/usr/local/lib/librkllmrt.so",
];

/// `LLMCallState`.
const RUN_NORMAL: c_int = 0;
const RUN_WAITING: c_int = 1;
const RUN_FINISH: c_int = 2;
const RUN_ERROR: c_int = 3;

/// `RKLLMInputType`: a text prompt.
const INPUT_PROMPT: c_int = 0;
/// `RKLLMInferMode`: write a reply.
const INFER_GENERATE: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy)]
struct ExtendParam {
    base_domain_id: i32,
    embed_flash: i8,
    enabled_cpus_num: i8,
    enabled_cpus_mask: u32,
    n_batch: u8,
    use_cross_attn: i8,
    reserved: [u8; 104],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Param {
    model_path: *const c_char,
    max_context_len: i32,
    max_new_tokens: i32,
    top_k: i32,
    n_keep: i32,
    top_p: f32,
    temperature: f32,
    repeat_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    mirostat: i32,
    mirostat_tau: f32,
    mirostat_eta: f32,
    skip_special_token: bool,
    ignore_eos_token: bool,
    is_async: bool,
    extend_param: ExtendParam,
}

/// The union in `RKLLMInput`. Only the prompt is used; the last member is there for the size
/// of the largest one, `RKLLMMultiModalInput` (24 pointers and sizes).
#[repr(C)]
union InputBody {
    prompt: *const c_char,
    largest: [u64; 24],
}

#[repr(C)]
struct Input {
    role: *const c_char,
    enable_thinking: bool,
    input_type: c_int,
    body: InputBody,
}

#[repr(C)]
struct InferParam {
    mode: c_int,
    lora_params: *mut c_void,
    prompt_cache_params: *mut c_void,
    sampling_params: *mut c_void,
    keep_history: c_int,
    max_new_tokens: i32,
}

#[repr(C)]
struct HiddenLayer {
    hidden_states: *const f32,
    embd_size: c_int,
    num_tokens: c_int,
}

#[repr(C)]
struct Logits {
    logits: *const f32,
    vocab_size: c_int,
    num_tokens: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PerfStat {
    prefill_time_ms: f32,
    prefill_tokens: c_int,
    generate_time_ms: f32,
    generate_tokens: c_int,
    memory_usage_mb: f32,
}

#[repr(C)]
struct RunResult {
    text: *const c_char,
    token_id: i32,
    last_hidden_layer: HiddenLayer,
    logits: Logits,
    perf: PerfStat,
}

type ResultCallback = unsafe extern "C" fn(*mut RunResult, *mut c_void, c_int) -> c_int;

#[repr(C)]
struct Callbacks {
    result_callback: Option<ResultCallback>,
    result_userdata: *mut c_void,
    tokenizer_callback: *mut c_void,
    tokenizer_userdata: *mut c_void,
    embed_callback: *mut c_void,
    embed_userdata: *mut c_void,
}

struct Api {
    create_default_param: unsafe extern "C" fn() -> Param,
    init: unsafe extern "C" fn(*mut *mut c_void, *mut Param, *mut Callbacks) -> c_int,
    run: unsafe extern "C" fn(*mut c_void, *mut Input, *mut InferParam, *mut c_void) -> c_int,
    set_chat_template:
        unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *const c_char) -> c_int,
    clear_kv_cache: unsafe extern "C" fn(*mut c_void, c_int, *mut c_int, *mut c_int) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    /// Kept so the functions above stay mapped.
    _library: libloading::Library,
}

impl Api {
    fn load(path: Option<&Path>) -> Result<Self> {
        let mut tried = Vec::new();
        let candidates: Vec<String> = match path {
            Some(path) => vec![path.display().to_string()],
            None => CANDIDATES.iter().map(|c| (*c).to_owned()).collect(),
        };
        for candidate in &candidates {
            // SAFETY: loading a library runs its initialisers. This is the vendor's runtime, the
            // same trust `duck-detect` gives their vision runtime.
            match unsafe { libloading::Library::new(candidate) } {
                Ok(library) => return Self::bind(library).with_context(|| candidate.clone()),
                Err(error) => tried.push(format!("{candidate}: {error}")),
            }
        }
        bail!("no RKLLM runtime ({})", tried.join("; "))
    }

    fn bind(library: libloading::Library) -> Result<Self> {
        // SAFETY: each symbol is given the type `rkllm.h` declares for it.
        unsafe {
            macro_rules! symbol {
                ($name:literal) => {
                    *library
                        .get(concat!($name, "\0").as_bytes())
                        .with_context(|| format!("the runtime has no {}", $name))?
                };
            }
            Ok(Self {
                create_default_param: symbol!("rkllm_createDefaultParam"),
                init: symbol!("rkllm_init"),
                run: symbol!("rkllm_run"),
                set_chat_template: symbol!("rkllm_set_chat_template"),
                clear_kv_cache: symbol!("rkllm_clear_kv_cache"),
                destroy: symbol!("rkllm_destroy"),
                _library: library,
            })
        }
    }
}

/// How a model is opened.
#[derive(Debug, Clone)]
pub struct Options {
    /// The most tokens the prompt and the reply may be together.
    pub max_context: i32,
    /// The most tokens of reply.
    pub max_new_tokens: i32,
    pub top_k: i32,
    pub top_p: f32,
    pub temperature: f32,
    pub repeat_penalty: f32,
    /// The processors the runtime's own threads may use; empty leaves it to the runtime.
    pub cpus: Vec<usize>,
    /// Read the word embeddings from the file as they are wanted, not into memory.
    pub embed_flash: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_context: 1024,
            max_new_tokens: 48,
            top_k: 40,
            top_p: 0.9,
            temperature: 0.8,
            repeat_penalty: 1.1,
            cpus: Vec::new(),
            embed_flash: true,
        }
    }
}

/// The runtime's own account of one run.
#[derive(Debug, Clone, Copy, Default)]
pub struct Perf {
    /// Reading the prompt, milliseconds and tokens.
    pub prefill_ms: f32,
    pub prefill_tokens: i32,
    /// Writing the reply, milliseconds and tokens.
    pub generate_ms: f32,
    pub generate_tokens: i32,
    /// The process's peak resident memory, megabytes.
    pub memory_mb: f32,
}

/// What a run hands to its caller's closure on the way.
struct Sink<'a> {
    on_text: &'a mut (dyn FnMut(&str) + Send),
    perf: Option<Perf>,
    failed: bool,
}

unsafe extern "C" fn on_result(
    result: *mut RunResult,
    userdata: *mut c_void,
    state: c_int,
) -> c_int {
    if userdata.is_null() {
        return 0;
    }
    // SAFETY: `userdata` is the `Sink` `Llm::run` passed to `rkllm_run`, which has not returned.
    let sink = unsafe { &mut *userdata.cast::<Sink>() };
    // A panic must not cross into C.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match state {
        RUN_NORMAL => {
            // SAFETY: the runtime's result, valid for this call.
            let text = unsafe { result.as_ref() }
                .filter(|r| !r.text.is_null())
                .map(|r| unsafe { CStr::from_ptr(r.text) }.to_string_lossy());
            if let Some(text) = text
                && !text.is_empty()
            {
                (sink.on_text)(&text);
            }
        }
        RUN_FINISH => {
            // SAFETY: as above.
            if let Some(result) = unsafe { result.as_ref() } {
                sink.perf = Some(Perf {
                    prefill_ms: result.perf.prefill_time_ms,
                    prefill_tokens: result.perf.prefill_tokens,
                    generate_ms: result.perf.generate_time_ms,
                    generate_tokens: result.perf.generate_tokens,
                    memory_mb: result.perf.memory_usage_mb,
                });
            }
        }
        RUN_ERROR => sink.failed = true,
        // Half a character so far: the rest comes with the next token.
        RUN_WAITING => {}
        _ => {}
    }));
    0
}

/// One model, loaded.
pub struct Llm {
    api: Api,
    handle: *mut c_void,
    /// The runtime is given pointers to these at `rkllm_init`; whether it copies them the header
    /// does not say, so they live as long as the handle.
    _model_path: CString,
    _callbacks: Box<Callbacks>,
}

// SAFETY: the handle is used from one thread at a time (`run` takes `&mut self`), and the
// runtime does not tie a handle to the thread that made it.
unsafe impl Send for Llm {}

impl Llm {
    /// Load `model` (a `.rkllm` file for this chip) with the runtime at `library`, or at the
    /// first of [`CANDIDATES`] that loads.
    pub fn open(library: Option<&Path>, model: &Path, options: &Options) -> Result<Self> {
        let api = Api::load(library)?;
        let model_path = CString::new(model.as_os_str().as_encoded_bytes())
            .context("the model's path has a NUL in it")?;
        if !model.is_file() {
            bail!("no model at {}", model.display());
        }
        // SAFETY: the runtime fills in its own struct.
        let mut param = unsafe { (api.create_default_param)() };
        param.model_path = model_path.as_ptr();
        param.max_context_len = options.max_context;
        param.max_new_tokens = options.max_new_tokens;
        param.top_k = options.top_k;
        param.top_p = options.top_p;
        param.temperature = options.temperature;
        param.repeat_penalty = options.repeat_penalty;
        param.frequency_penalty = 0.0;
        param.presence_penalty = 0.0;
        param.skip_special_token = true;
        param.is_async = false;
        param.extend_param.base_domain_id = 0;
        param.extend_param.embed_flash = i8::from(options.embed_flash);
        if !options.cpus.is_empty() {
            let mut mask = 0u32;
            for cpu in &options.cpus {
                if *cpu >= 32 {
                    bail!("processor {cpu} does not fit the runtime's mask");
                }
                mask |= 1 << cpu;
            }
            param.extend_param.enabled_cpus_mask = mask;
            param.extend_param.enabled_cpus_num = options.cpus.len() as i8;
        }
        let mut callbacks = Box::new(Callbacks {
            result_callback: Some(on_result),
            result_userdata: std::ptr::null_mut(),
            tokenizer_callback: std::ptr::null_mut(),
            tokenizer_userdata: std::ptr::null_mut(),
            embed_callback: std::ptr::null_mut(),
            embed_userdata: std::ptr::null_mut(),
        });
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: the pointers are to live values that outlive the handle (see the struct).
        let status = unsafe { (api.init)(&mut handle, &mut param, &mut *callbacks) };
        if status != 0 || handle.is_null() {
            bail!(
                "rkllm_init failed with {status} for {} (the runtime prints why on stderr)",
                model.display()
            );
        }
        Ok(Self {
            api,
            handle,
            _model_path: model_path,
            _callbacks: callbacks,
        })
    }

    /// Replace the model's own chat template: what goes before everything, before the user's
    /// turn and after it. The strings are the model's own markers, written out.
    pub fn set_chat_template(&mut self, system: &str, prefix: &str, postfix: &str) -> Result<()> {
        let (system, prefix, postfix) = (
            CString::new(system)?,
            CString::new(prefix)?,
            CString::new(postfix)?,
        );
        // SAFETY: three NUL-terminated strings, which the call copies or reads before returning.
        let status = unsafe {
            (self.api.set_chat_template)(
                self.handle,
                system.as_ptr(),
                prefix.as_ptr(),
                postfix.as_ptr(),
            )
        };
        if status != 0 {
            bail!("rkllm_set_chat_template failed with {status}");
        }
        Ok(())
    }

    /// Forget what has been said so far, the system prompt too unless `keep_system`.
    pub fn clear(&mut self, keep_system: bool) -> Result<()> {
        // SAFETY: null ranges mean the whole cache.
        let status = unsafe {
            (self.api.clear_kv_cache)(
                self.handle,
                c_int::from(keep_system),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            bail!("rkllm_clear_kv_cache failed with {status}");
        }
        Ok(())
    }

    /// One turn: `prompt` as the user's message, the reply handed to `on_text` a token at a
    /// time as it is written. Nothing of the turn is kept for the next. Returns when the reply
    /// is complete.
    pub fn run(
        &mut self,
        prompt: &str,
        thinking: bool,
        mut on_text: impl FnMut(&str) + Send,
    ) -> Result<Perf> {
        let prompt = CString::new(prompt).context("the prompt has a NUL in it")?;
        let mut input = Input {
            role: c"user".as_ptr(),
            enable_thinking: thinking,
            input_type: INPUT_PROMPT,
            body: InputBody { largest: [0; 24] },
        };
        input.body.prompt = prompt.as_ptr();
        let mut infer = InferParam {
            mode: INFER_GENERATE,
            lora_params: std::ptr::null_mut(),
            prompt_cache_params: std::ptr::null_mut(),
            sampling_params: std::ptr::null_mut(),
            keep_history: 0,
            max_new_tokens: 0,
        };
        let mut sink = Sink {
            on_text: &mut on_text,
            perf: None,
            failed: false,
        };
        // SAFETY: every pointer is to a value that lives until this call returns, and the
        // runtime calls `on_result` with `sink` only during it.
        let status = unsafe {
            (self.api.run)(
                self.handle,
                &mut input,
                &mut infer,
                (&raw mut sink).cast::<c_void>(),
            )
        };
        if status != 0 {
            bail!("rkllm_run failed with {status}");
        }
        if sink.failed {
            bail!("the runtime reported an error during the run");
        }
        sink.perf
            .ok_or_else(|| anyhow!("the run ended without the runtime saying it had finished"))
    }
}

impl Drop for Llm {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and is not used again.
        unsafe {
            (self.api.destroy)(self.handle);
        }
    }
}

/// ChatML, the turn markers Qwen and MiniCPM4 were trained with, as the three strings
/// [`Llm::set_chat_template`] takes. `empty_think` ends the template with an empty block of
/// thought, which is how Qwen3 is told to answer at once.
pub fn chatml(system: &str, empty_think: bool) -> (String, String, String) {
    let system = if system.is_empty() {
        String::new()
    } else {
        format!("<|im_start|>system\n{system}<|im_end|>\n")
    };
    let mut postfix = "<|im_end|>\n<|im_start|>assistant\n".to_owned();
    if empty_think {
        postfix.push_str("<think>\n\n</think>\n\n");
    }
    (system, "<|im_start|>user\n".to_owned(), postfix)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sizes `rkllm.h` (v1.3.1) gives these on a 64-bit target, worked out from the header
    /// by hand. A field added or dropped here shows up as a wrong size.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn the_structs_are_the_headers_size() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<ExtendParam>(), 120);
        assert_eq!(offset_of!(ExtendParam, enabled_cpus_mask), 8);
        assert_eq!(offset_of!(ExtendParam, reserved), 14);
        assert_eq!(offset_of!(Param, skip_special_token), 56);
        assert_eq!(offset_of!(Param, extend_param), 60);
        assert_eq!(size_of::<Param>(), 184);
        assert_eq!(offset_of!(Input, input_type), 12);
        assert_eq!(offset_of!(Input, body), 16);
        assert_eq!(size_of::<Input>(), 16 + 192);
        assert_eq!(size_of::<InferParam>(), 40);
        assert_eq!(offset_of!(RunResult, perf), 48);
        assert_eq!(size_of::<RunResult>(), 72);
        assert_eq!(size_of::<Callbacks>(), 48);
    }

    #[test]
    fn chatml_is_the_three_strings() {
        let (system, prefix, postfix) = chatml("You are a duck.", false);
        assert_eq!(system, "<|im_start|>system\nYou are a duck.<|im_end|>\n");
        assert_eq!(prefix, "<|im_start|>user\n");
        assert_eq!(postfix, "<|im_end|>\n<|im_start|>assistant\n");
        assert!(chatml("", true).2.ends_with("</think>\n\n"));
        assert!(chatml("", true).0.is_empty());
    }
}
