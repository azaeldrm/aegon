#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "aegon.h"

#define AEGON_LOG_TAG "AegonJNI"
#define AEGON_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, AEGON_LOG_TAG, __VA_ARGS__)

namespace {

JavaVM* g_jvm = nullptr;
jclass g_exception_class = nullptr;
jmethodID g_exception_ctor = nullptr;
jclass g_stats_class = nullptr;
jmethodID g_stats_ctor = nullptr;

constexpr const char* kExceptionClassName = "expo/modules/aegon/AegonNativeException";
constexpr const char* kStatsClassName = "expo/modules/aegon/NativeStats";

const char* status_name(aegon_status_t status) {
    switch (status) {
        case AEGON_OK: return "AEGON_OK";
        case AEGON_ERR_INVALID_ARG: return "AEGON_ERR_INVALID_ARG";
        case AEGON_ERR_IO: return "AEGON_ERR_IO";
        case AEGON_ERR_FORMAT: return "AEGON_ERR_FORMAT";
        case AEGON_ERR_BACKEND: return "AEGON_ERR_BACKEND";
        case AEGON_ERR_OOM: return "AEGON_ERR_OOM";
        case AEGON_ERR_CONTEXT_FULL: return "AEGON_ERR_CONTEXT_FULL";
        default: return "AEGON_ERR_UNKNOWN";
    }
}

std::string build_error_message(aegon_status_t status, const char* fallback_context) {
    const char* err = aegon_last_error();
    if (err != nullptr && err[0] != '\0') {
        return std::string(err);
    }
    std::string msg = status_name(status);
    if (fallback_context != nullptr && fallback_context[0] != '\0') {
        msg += ": ";
        msg += fallback_context;
    }
    return msg;
}

void throw_aegon_exception(JNIEnv* env, aegon_status_t status, const char* fallback_context) {
    if (env == nullptr || env->ExceptionCheck()) {
        return;
    }

    const std::string message = build_error_message(status, fallback_context);

    jclass exc_cls = g_exception_class;
    jmethodID exc_ctor = g_exception_ctor;
    jclass local_cls = nullptr;

    if (exc_cls == nullptr || exc_ctor == nullptr) {
        local_cls = env->FindClass(kExceptionClassName);
        if (local_cls != nullptr) {
            exc_cls = local_cls;
            exc_ctor = env->GetMethodID(local_cls, "<init>", "(ILjava/lang/String;)V");
        } else {
            env->ExceptionClear();
        }
    }

    if (exc_cls != nullptr && exc_ctor != nullptr) {
        jstring jmsg = env->NewStringUTF(message.c_str());
        if (jmsg != nullptr) {
            jobject exc_obj = env->NewObject(exc_cls, exc_ctor, static_cast<jint>(status), jmsg);
            env->DeleteLocalRef(jmsg);
            if (exc_obj != nullptr) {
                env->Throw(static_cast<jthrowable>(exc_obj));
                env->DeleteLocalRef(exc_obj);
                if (local_cls != nullptr) {
                    env->DeleteLocalRef(local_cls);
                }
                return;
            }
        }
    }

    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }

    // Fallback to java.lang.RuntimeException if custom class lookup failed.
    jclass runtime_cls = env->FindClass("java/lang/RuntimeException");
    if (runtime_cls != nullptr) {
        env->ThrowNew(runtime_cls, message.c_str());
        env->DeleteLocalRef(runtime_cls);
    }
}

void throw_invalid_arg(JNIEnv* env, const char* message) {
    throw_aegon_exception(env, AEGON_ERR_INVALID_ARG, message);
}

// Copies a Java String into a std::string without keeping JNI references pinned across native calls.
bool copy_jstring_utf8(JNIEnv* env, jstring jstr, std::string& out) {
    out.clear();
    if (jstr == nullptr) {
        return false;
    }
    const char* utf = env->GetStringUTFChars(jstr, nullptr);
    if (utf == nullptr) {
        return false;
    }
    out.assign(utf);
    env->ReleaseStringUTFChars(jstr, utf);
    return true;
}

// Copies a Java byte[] into a std::vector<char> without pinning GC arrays during inference.
bool copy_jbytearray(JNIEnv* env, jbyteArray arr, std::vector<char>& out) {
    out.clear();
    if (arr == nullptr) {
        return false;
    }
    const jsize len = env->GetArrayLength(arr);
    if (len < 0) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
        env->GetByteArrayRegion(arr, 0, len, reinterpret_cast<jbyte*>(out.data()));
        if (env->ExceptionCheck()) {
            out.clear();
            return false;
        }
    }
    return true;
}

template <typename T>
T* from_handle(jlong handle) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(handle));
}

template <typename T>
jlong to_handle(T* ptr) {
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(ptr));
}

// RAII guard for attaching an arbitrary native thread to the JVM and detaching on scope exit.
class ScopedJniAttach {
public:
    explicit ScopedJniAttach(JavaVM* jvm) : jvm_(jvm) {
        if (jvm_ == nullptr) {
            return;
        }
        const jint res = jvm_->GetEnv(reinterpret_cast<void**>(&env_), JNI_VERSION_1_6);
        if (res == JNI_EDETACHED) {
            if (jvm_->AttachCurrentThread(&env_, nullptr) == JNI_OK) {
                attached_ = true;
            } else {
                env_ = nullptr;
            }
        } else if (res != JNI_OK) {
            env_ = nullptr;
        }
    }

    ~ScopedJniAttach() {
        if (attached_ && jvm_ != nullptr) {
            jvm_->DetachCurrentThread();
        }
    }

    ScopedJniAttach(const ScopedJniAttach&) = delete;
    ScopedJniAttach& operator=(const ScopedJniAttach&) = delete;

    JNIEnv* env() const { return env_; }

private:
    JavaVM* jvm_ = nullptr;
    JNIEnv* env_ = nullptr;
    bool attached_ = false;
};

struct TokenCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_token_method = nullptr;
    bool callback_threw = false;
    jthrowable pending_exception = nullptr;

    ~TokenCallbackContext() {
        if (jvm == nullptr) {
            return;
        }
        if (callback_global_ref == nullptr && pending_exception == nullptr) {
            return;
        }
        ScopedJniAttach guard(jvm);
        JNIEnv* env = guard.env();
        if (env == nullptr) {
            return;
        }
        if (callback_global_ref != nullptr) {
            env->DeleteGlobalRef(callback_global_ref);
            callback_global_ref = nullptr;
        }
        if (pending_exception != nullptr) {
            env->DeleteGlobalRef(pending_exception);
            pending_exception = nullptr;
        }
    }
};

extern "C" {

static int aegon_token_trampoline(
    int32_t token_id,
    const char* piece_utf8,
    size_t piece_len,
    void* user_data
) {
    auto* ctx = static_cast<TokenCallbackContext*>(user_data);
    if (ctx == nullptr || ctx->callback_global_ref == nullptr || ctx->on_token_method == nullptr) {
        return 0;
    }

    ScopedJniAttach guard(ctx->jvm);
    JNIEnv* env = guard.env();
    if (env == nullptr) {
        AEGON_LOGE("Failed to acquire JNIEnv in token callback");
        return 1;
    }

    if (piece_len > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        AEGON_LOGE("Token piece length overflows jsize: %zu", piece_len);
        return 1;
    }

    const jsize jlen = static_cast<jsize>(piece_len);
    jbyteArray piece_bytes = env->NewByteArray(jlen);
    if (piece_bytes == nullptr) {
        if (env->ExceptionCheck()) {
            jthrowable exc = env->ExceptionOccurred();
            env->ExceptionClear();
            if (exc != nullptr) {
                ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
                env->DeleteLocalRef(exc);
            }
            ctx->callback_threw = true;
        }
        return 1;
    }

    if (jlen > 0 && piece_utf8 != nullptr) {
        env->SetByteArrayRegion(piece_bytes, 0, jlen, reinterpret_cast<const jbyte*>(piece_utf8));
    }

    const jboolean should_stop = env->CallBooleanMethod(
        ctx->callback_global_ref,
        ctx->on_token_method,
        static_cast<jint>(token_id),
        piece_bytes
    );

    // Always delete local refs immediately so multi-thousand-token streams never overflow the local ref table.
    env->DeleteLocalRef(piece_bytes);

    if (env->ExceptionCheck()) {
        jthrowable exc = env->ExceptionOccurred();
        env->ExceptionClear();
        if (exc != nullptr) {
            ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
            env->DeleteLocalRef(exc);
        }
        ctx->callback_threw = true;
        return 1;
    }

    return should_stop ? 1 : 0;
}

}  // extern "C"

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* /*reserved*/) {
    g_jvm = vm;

    JNIEnv* env = nullptr;
    if (vm == nullptr || vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK || env == nullptr) {
        return JNI_ERR;
    }

    if (jclass exc_cls = env->FindClass(kExceptionClassName)) {
        g_exception_class = static_cast<jclass>(env->NewGlobalRef(exc_cls));
        g_exception_ctor = env->GetMethodID(exc_cls, "<init>", "(ILjava/lang/String;)V");
        env->DeleteLocalRef(exc_cls);
    } else {
        env->ExceptionClear();
    }

    if (jclass stats_cls = env->FindClass(kStatsClassName)) {
        g_stats_class = static_cast<jclass>(env->NewGlobalRef(stats_cls));
        g_stats_ctor = env->GetMethodID(stats_cls, "<init>", "(IIDIDJ)V");
        env->DeleteLocalRef(stats_cls);
    } else {
        env->ExceptionClear();
    }

    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* /*reserved*/) {
    JNIEnv* env = nullptr;
    if (vm != nullptr && vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK && env != nullptr) {
        if (g_exception_class != nullptr) {
            env->DeleteGlobalRef(g_exception_class);
            g_exception_class = nullptr;
            g_exception_ctor = nullptr;
        }
        if (g_stats_class != nullptr) {
            env->DeleteGlobalRef(g_stats_class);
            g_stats_class = nullptr;
            g_stats_ctor = nullptr;
        }
    }
    g_jvm = nullptr;
}

JNIEXPORT jlong JNICALL Java_expo_modules_aegon_AegonNative_nativeCreateEngine(
    JNIEnv* env,
    jclass /*clazz*/,
    jint backend,
    jint num_threads,
    jstring dsp_lib_dir
) {
    if (backend < AEGON_BACKEND_AUTO || backend > AEGON_BACKEND_HYBRID) {
        throw_invalid_arg(env, "Invalid aegon_backend_t value");
        return 0;
    }

    std::string dsp_dir_str;
    const bool has_dsp_dir = copy_jstring_utf8(env, dsp_lib_dir, dsp_dir_str) && !dsp_dir_str.empty();

    aegon_engine_opts_t opts{};
    opts.backend = static_cast<aegon_backend_t>(backend);
    opts.num_threads = num_threads > 0 ? static_cast<uint32_t>(num_threads) : 0u;
    opts.dsp_lib_dir = has_dsp_dir ? dsp_dir_str.c_str() : nullptr;

    aegon_engine_t* engine = nullptr;
    const aegon_status_t status = aegon_engine_create(&opts, &engine);
    if (status != AEGON_OK || engine == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_BACKEND, "aegon_engine_create failed");
        return 0;
    }

    return to_handle(engine);
}

JNIEXPORT void JNICALL Java_expo_modules_aegon_AegonNative_nativeDestroyEngine(
    JNIEnv* /*env*/,
    jclass /*clazz*/,
    jlong engine_ptr
) {
    if (engine_ptr != 0) {
        aegon_engine_destroy(from_handle<aegon_engine_t>(engine_ptr));
    }
}

JNIEXPORT jlong JNICALL Java_expo_modules_aegon_AegonNative_nativeLoadModel(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong engine_ptr,
    jstring model_path
) {
    if (engine_ptr == 0 || model_path == nullptr) {
        throw_invalid_arg(env, "engine_ptr and model_path must be non-null");
        return 0;
    }

    std::string path_str;
    if (!copy_jstring_utf8(env, model_path, path_str) || path_str.empty()) {
        throw_invalid_arg(env, "model_path must be a non-empty string");
        return 0;
    }

    aegon_model_t* model = nullptr;
    const aegon_status_t status = aegon_model_load(
        from_handle<aegon_engine_t>(engine_ptr),
        path_str.c_str(),
        &model
    );
    if (status != AEGON_OK || model == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_IO, "aegon_model_load failed");
        return 0;
    }

    return to_handle(model);
}

JNIEXPORT void JNICALL Java_expo_modules_aegon_AegonNative_nativeFreeModel(
    JNIEnv* /*env*/,
    jclass /*clazz*/,
    jlong model_ptr
) {
    if (model_ptr != 0) {
        aegon_model_free(from_handle<aegon_model_t>(model_ptr));
    }
}

JNIEXPORT jlong JNICALL Java_expo_modules_aegon_AegonNative_nativeCreateSession(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong model_ptr,
    jint max_context_len,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed
) {
    if (model_ptr == 0) {
        throw_invalid_arg(env, "model_ptr must be non-null");
        return 0;
    }

    aegon_session_opts_t opts{};
    opts.max_context_len = max_context_len > 0 ? static_cast<uint32_t>(max_context_len) : 0u;
    opts.temperature = temperature;
    opts.top_p = top_p;
    opts.top_k = top_k > 0 ? static_cast<uint32_t>(top_k) : 0u;
    opts.seed = static_cast<uint64_t>(seed);

    aegon_session_t* session = nullptr;
    const aegon_status_t status = aegon_session_create(
        from_handle<aegon_model_t>(model_ptr),
        &opts,
        &session
    );
    if (status != AEGON_OK || session == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_BACKEND, "aegon_session_create failed");
        return 0;
    }

    return to_handle(session);
}

JNIEXPORT void JNICALL Java_expo_modules_aegon_AegonNative_nativeResetSession(
    JNIEnv* /*env*/,
    jclass /*clazz*/,
    jlong session_ptr
) {
    if (session_ptr != 0) {
        aegon_session_reset(from_handle<aegon_session_t>(session_ptr));
    }
}

JNIEXPORT void JNICALL Java_expo_modules_aegon_AegonNative_nativeDestroySession(
    JNIEnv* /*env*/,
    jclass /*clazz*/,
    jlong session_ptr
) {
    if (session_ptr != 0) {
        aegon_session_destroy(from_handle<aegon_session_t>(session_ptr));
    }
}

JNIEXPORT jintArray JNICALL Java_expo_modules_aegon_AegonNative_nativeTokenize(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong model_ptr,
    jbyteArray text_utf8,
    jboolean add_bos
) {
    if (model_ptr == 0 || text_utf8 == nullptr) {
        throw_invalid_arg(env, "model_ptr and text_utf8 must be non-null");
        return nullptr;
    }

    std::vector<char> text_bytes;
    if (!copy_jbytearray(env, text_utf8, text_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_arg(env, "Failed to read text_utf8 byte array");
        }
        return nullptr;
    }

    const auto* model = from_handle<const aegon_model_t>(model_ptr);
    const char* text_ptr = text_bytes.empty() ? "" : text_bytes.data();

    size_t token_count = 0;
    aegon_status_t status = aegon_tokenize(
        model,
        text_ptr,
        text_bytes.size(),
        add_bos ? 1 : 0,
        nullptr,
        0,
        &token_count
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_tokenize count query failed");
        return nullptr;
    }

    if (token_count > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        throw_aegon_exception(env, AEGON_ERR_OOM, "Token count exceeds JNI array limit");
        return nullptr;
    }

    std::vector<int32_t> tokens(token_count);
    if (token_count > 0) {
        size_t written = 0;
        status = aegon_tokenize(
            model,
            text_ptr,
            text_bytes.size(),
            add_bos ? 1 : 0,
            tokens.data(),
            tokens.size(),
            &written
        );
        if (status != AEGON_OK) {
            throw_aegon_exception(env, status, "aegon_tokenize failed");
            return nullptr;
        }
        token_count = std::min(written, tokens.size());
    }

    jintArray result = env->NewIntArray(static_cast<jsize>(token_count));
    if (result == nullptr) {
        return nullptr;
    }
    if (token_count > 0) {
        env->SetIntArrayRegion(
            result,
            0,
            static_cast<jsize>(token_count),
            reinterpret_cast<const jint*>(tokens.data())
        );
    }
    return result;
}

JNIEXPORT void JNICALL Java_expo_modules_aegon_AegonNative_nativeGenerate(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jint max_new_tokens,
    jobject callback
) {
    if (session_ptr == 0 || prompt_utf8 == nullptr) {
        throw_invalid_arg(env, "session_ptr and prompt_utf8 must be non-null");
        return;
    }

    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_utf8, prompt_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_arg(env, "Failed to read prompt_utf8 byte array");
        }
        return;
    }

    TokenCallbackContext cb_ctx{};
    JavaVM* vm = g_jvm;
    if (vm == nullptr) {
        env->GetJavaVM(&vm);
    }
    cb_ctx.jvm = vm;

    aegon_token_cb native_cb = nullptr;
    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls == nullptr) {
            throw_invalid_arg(env, "Failed to inspect TokenCallback class");
            return;
        }
        jmethodID method_id = env->GetMethodID(cb_cls, "onToken", "(I[B)Z");
        env->DeleteLocalRef(cb_cls);
        if (method_id == nullptr) {
            return;  // NoSuchMethodError is already pending in env.
        }

        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        if (cb_ctx.callback_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OOM, "Failed to create GlobalRef for TokenCallback");
            return;
        }
        cb_ctx.on_token_method = method_id;
        native_cb = aegon_token_trampoline;
    }

    const uint32_t max_tokens = max_new_tokens > 0 ? static_cast<uint32_t>(max_new_tokens) : 0u;
    const char* prompt_ptr = prompt_bytes.empty() ? "" : prompt_bytes.data();

    const aegon_status_t status = aegon_generate(
        from_handle<aegon_session_t>(session_ptr),
        prompt_ptr,
        prompt_bytes.size(),
        max_tokens,
        native_cb,
        &cb_ctx
    );

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return;
    }

    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_generate failed");
    }
}

JNIEXPORT jobject JNICALL Java_expo_modules_aegon_AegonNative_nativeGetStats(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return nullptr;
    }

    aegon_stats_t stats{};
    const aegon_status_t status = aegon_session_get_stats(
        from_handle<const aegon_session_t>(session_ptr),
        &stats
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_stats failed");
        return nullptr;
    }

    jclass stats_cls = g_stats_class;
    jmethodID stats_ctor = g_stats_ctor;
    jclass local_cls = nullptr;

    if (stats_cls == nullptr || stats_ctor == nullptr) {
        local_cls = env->FindClass(kStatsClassName);
        if (local_cls == nullptr) {
            return nullptr;
        }
        stats_cls = local_cls;
        stats_ctor = env->GetMethodID(local_cls, "<init>", "(IIDIDJ)V");
        if (stats_ctor == nullptr) {
            env->DeleteLocalRef(local_cls);
            return nullptr;
        }
    }

    jobject result = env->NewObject(
        stats_cls,
        stats_ctor,
        static_cast<jint>(stats.active_backend),
        static_cast<jint>(stats.prefill_tokens),
        static_cast<jdouble>(stats.prefill_ms),
        static_cast<jint>(stats.decode_tokens),
        static_cast<jdouble>(stats.decode_ms),
        static_cast<jlong>(stats.vtcm_bytes)
    );

    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }

    return result;
}

}  // extern "C"
