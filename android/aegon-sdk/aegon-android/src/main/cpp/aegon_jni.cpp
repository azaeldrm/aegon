#include <jni.h>
#include <android/log.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "aegon.h"

#define AEGON_LOG_TAG "Aegon"
#define AEGON_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, AEGON_LOG_TAG, __VA_ARGS__)

namespace {

JavaVM* g_jvm = nullptr;
pthread_key_t g_detach_key;
std::atomic<bool> g_detach_key_ready{false};

jclass g_string_class = nullptr;
jmethodID g_string_bytes_charset_ctor = nullptr;
jobject g_utf8_charset = nullptr;
jclass g_exception_class = nullptr;
jmethodID g_exception_factory = nullptr;
jclass g_model_info_class = nullptr;
jmethodID g_model_info_ctor = nullptr;
jclass g_result_class = nullptr;
jmethodID g_result_ctor = nullptr;
jclass g_stats_class = nullptr;
jmethodID g_stats_ctor = nullptr;
jclass g_spec_stats_class = nullptr;
jmethodID g_spec_stats_ctor = nullptr;
jclass g_vision_stats_class = nullptr;
jmethodID g_vision_stats_ctor = nullptr;
jclass g_raw_token_class = nullptr;
jmethodID g_raw_token_method = nullptr;
jclass g_raw_hardware_class = nullptr;
jmethodID g_raw_hardware_method = nullptr;
jclass g_raw_log_class = nullptr;
jmethodID g_raw_log_method = nullptr;
jclass g_pack_progress_class = nullptr;
jmethodID g_pack_progress_method = nullptr;

constexpr const char* kExceptionClassName = "dev/aegoninfer/aegon/AegonException";
constexpr const char* kExceptionFactorySig = "(ILjava/lang/String;)Ldev/aegoninfer/aegon/AegonException;";
constexpr const char* kModelInfoClassName = "dev/aegoninfer/aegon/NativeModelInfo";
constexpr const char* kModelInfoCtorSig = "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;JIIIZZIJ)V";
constexpr const char* kResultClassName = "dev/aegoninfer/aegon/NativeResult";
constexpr const char* kResultCtorSig = "(JIZIDDDZIDIDJ)V";
constexpr const char* kStatsClassName = "dev/aegoninfer/aegon/NativeStats";
constexpr const char* kStatsCtorSig = "(IIDIDJ)V";
constexpr const char* kSpecStatsClassName = "dev/aegoninfer/aegon/NativeSpecStats";
constexpr const char* kSpecStatsCtorSig = "(JJJJJJJDDD)V";
constexpr const char* kVisionStatsClassName = "dev/aegoninfer/aegon/NativeVisionStats";
constexpr const char* kVisionStatsCtorSig = "(IIDDI)V";
constexpr const char* kRawTokenClassName = "dev/aegoninfer/aegon/RawTokenCallback";
constexpr const char* kRawTokenSig = "(I[B)Z";
constexpr const char* kRawHardwareClassName = "dev/aegoninfer/aegon/RawHardwareCallback";
constexpr const char* kRawHardwareSig = "(IIIJD)V";
constexpr const char* kRawLogClassName = "dev/aegoninfer/aegon/RawLogCallback";
constexpr const char* kRawLogSig = "(ILjava/lang/String;)V";
constexpr const char* kPackProgressClassName = "dev/aegoninfer/aegon/AegonPackProgressCallback";
constexpr const char* kPackProgressSig = "(FLjava/lang/String;)Z";

void detach_current_thread_destructor(void* value) {
    if (value != nullptr && g_jvm != nullptr) {
        g_jvm->DetachCurrentThread();
    }
}

JNIEnv* get_or_attach_env_tls() {
    if (g_jvm == nullptr) {
        return nullptr;
    }
    JNIEnv* env = nullptr;
    const jint res = g_jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
    if (res == JNI_OK) {
        return env;
    }
    if (res == JNI_EDETACHED) {
        if (g_jvm->AttachCurrentThread(&env, nullptr) != JNI_OK || env == nullptr) {
            return nullptr;
        }
        if (g_detach_key_ready.load(std::memory_order_acquire)) {
            pthread_setspecific(g_detach_key, reinterpret_cast<void*>(1));
        }
        return env;
    }
    return nullptr;
}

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

struct HardwareCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_event_method = nullptr;

    ~HardwareCallbackContext() {
        if (jvm == nullptr || callback_global_ref == nullptr) {
            return;
        }
        ScopedJniAttach guard(jvm);
        JNIEnv* env = guard.env();
        if (env != nullptr) {
            env->DeleteGlobalRef(callback_global_ref);
            callback_global_ref = nullptr;
        }
    }
};

struct LogCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_log_method = nullptr;

    ~LogCallbackContext() {
        if (jvm == nullptr || callback_global_ref == nullptr) {
            return;
        }
        ScopedJniAttach guard(jvm);
        JNIEnv* env = guard.env();
        if (env != nullptr) {
            env->DeleteGlobalRef(callback_global_ref);
            callback_global_ref = nullptr;
        }
    }
};

std::mutex g_log_mutex;
std::shared_ptr<LogCallbackContext> g_log_ctx;

std::mutex g_hw_mutex;
std::atomic<uintptr_t> g_next_hw_id{1};
std::unordered_map<jlong, uintptr_t> g_hw_id_by_engine;
std::unordered_map<uintptr_t, std::shared_ptr<HardwareCallbackContext>> g_hw_ctx_by_id;

inline void clear_pending_exception(JNIEnv* env) {
    if (env != nullptr && env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

jstring new_jstring_from_utf8(JNIEnv* env, const char* data, size_t len) {
    if (env == nullptr) {
        return nullptr;
    }
    if (len > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        len = static_cast<size_t>(std::numeric_limits<jsize>::max());
    }

    const jsize jlen = static_cast<jsize>(len);
    jbyteArray bytes = env->NewByteArray(jlen);
    if (bytes == nullptr) {
        return nullptr;
    }
    if (jlen > 0 && data != nullptr) {
        env->SetByteArrayRegion(bytes, 0, jlen, reinterpret_cast<const jbyte*>(data));
        if (env->ExceptionCheck()) {
            env->DeleteLocalRef(bytes);
            return nullptr;
        }
    }

    jclass string_cls = g_string_class;
    jmethodID string_ctor = g_string_bytes_charset_ctor;
    jobject utf8_charset = g_utf8_charset;
    jclass local_string_cls = nullptr;
    jobject local_utf8_charset = nullptr;

    if (string_cls == nullptr || string_ctor == nullptr) {
        local_string_cls = env->FindClass("java/lang/String");
        if (local_string_cls != nullptr) {
            string_cls = local_string_cls;
            string_ctor = env->GetMethodID(local_string_cls, "<init>", "([BLjava/nio/charset/Charset;)V");
            if (string_ctor == nullptr) {
                clear_pending_exception(env);
            }
        } else {
            clear_pending_exception(env);
        }
    }

    if (string_cls != nullptr && string_ctor != nullptr && utf8_charset == nullptr) {
        jclass sc_cls = env->FindClass("java/nio/charset/StandardCharsets");
        if (sc_cls != nullptr) {
            jfieldID utf8_fid = env->GetStaticFieldID(sc_cls, "UTF_8", "Ljava/nio/charset/Charset;");
            if (utf8_fid != nullptr) {
                local_utf8_charset = env->GetStaticObjectField(sc_cls, utf8_fid);
                if (local_utf8_charset != nullptr && !env->ExceptionCheck()) {
                    utf8_charset = local_utf8_charset;
                } else {
                    clear_pending_exception(env);
                }
            } else {
                clear_pending_exception(env);
            }
            env->DeleteLocalRef(sc_cls);
        } else {
            clear_pending_exception(env);
        }
    }

    jstring result = nullptr;
    if (string_cls != nullptr && string_ctor != nullptr && utf8_charset != nullptr) {
        result = static_cast<jstring>(env->NewObject(string_cls, string_ctor, bytes, utf8_charset));
    }

    env->DeleteLocalRef(bytes);
    if (local_utf8_charset != nullptr) {
        env->DeleteLocalRef(local_utf8_charset);
    }
    if (local_string_cls != nullptr) {
        env->DeleteLocalRef(local_string_cls);
    }
    return result;
}

jstring new_jstring_from_cstr(JNIEnv* env, const char* str) {
    if (str == nullptr) {
        return new_jstring_from_utf8(env, "", 0);
    }
    return new_jstring_from_utf8(env, str, std::strlen(str));
}

jstring new_jstring_from_utf8(JNIEnv* env, const std::string& str) {
    return new_jstring_from_utf8(env, str.data(), str.size());
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool copy_jstring_utf8(JNIEnv* env, jstring jstr, std::string& out) {
    out.clear();
    if (env == nullptr || jstr == nullptr) {
        return false;
    }
    const jsize len = env->GetStringLength(jstr);
    if (len <= 0) {
        return true;
    }
    const jchar* chars = env->GetStringChars(jstr, nullptr);
    if (chars == nullptr) {
        return false;
    }

    out.reserve(static_cast<size_t>(len));
    for (jsize i = 0; i < len; ++i) {
        const uint32_t c = static_cast<uint32_t>(chars[i]);
        if (c >= 0xD800u && c <= 0xDBFFu) {
            if (i + 1 < len) {
                const uint32_t low = static_cast<uint32_t>(chars[i + 1]);
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                    const uint32_t cp = 0x10000u + (((c - 0xD800u) << 10) | (low - 0xDC00u));
                    append_utf8_codepoint(out, cp);
                    ++i;
                    continue;
                }
            }
            append_utf8_codepoint(out, 0xFFFDu);
        } else if (c >= 0xDC00u && c <= 0xDFFFu) {
            append_utf8_codepoint(out, 0xFFFDu);
        } else {
            append_utf8_codepoint(out, c);
        }
    }

    env->ReleaseStringChars(jstr, chars);
    return true;
}

bool copy_jbytearray(JNIEnv* env, jbyteArray arr, std::vector<char>& out) {
    out.clear();
    if (env == nullptr || arr == nullptr) {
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

std::string build_error_message(aegon_status status, const char* fallback_context) {
    const char* err = aegon_last_error();
    if (err != nullptr && err[0] != '\0') {
        return std::string(err);
    }
    const char* name = aegon_status_name(status);
    std::string msg = (name != nullptr) ? name : "UNKNOWN";
    if (fallback_context != nullptr && fallback_context[0] != '\0') {
        msg += ": ";
        msg += fallback_context;
    }
    return msg;
}

void throw_aegon_exception(JNIEnv* env, aegon_status status, const char* fallback_context) {
    if (env == nullptr || env->ExceptionCheck()) {
        return;
    }

    const std::string message = build_error_message(status, fallback_context);

    jclass exc_cls = g_exception_class;
    jmethodID exc_factory = g_exception_factory;
    jclass local_cls = nullptr;

    if (exc_cls == nullptr || exc_factory == nullptr) {
        local_cls = env->FindClass(kExceptionClassName);
        if (local_cls != nullptr) {
            exc_cls = local_cls;
            exc_factory = env->GetStaticMethodID(local_cls, "fromNativeStatus", kExceptionFactorySig);
            if (exc_factory == nullptr) {
                clear_pending_exception(env);
            }
        } else {
            clear_pending_exception(env);
        }
    }

    if (exc_cls != nullptr && exc_factory != nullptr) {
        jstring jmsg = new_jstring_from_utf8(env, message);
        if (jmsg != nullptr) {
            jobject exc_obj = env->CallStaticObjectMethod(
                exc_cls,
                exc_factory,
                static_cast<jint>(status),
                jmsg
            );
            env->DeleteLocalRef(jmsg);
            if (exc_obj != nullptr && !env->ExceptionCheck()) {
                env->Throw(static_cast<jthrowable>(exc_obj));
                env->DeleteLocalRef(exc_obj);
                if (local_cls != nullptr) {
                    env->DeleteLocalRef(local_cls);
                }
                return;
            }
            if (exc_obj != nullptr) {
                env->DeleteLocalRef(exc_obj);
            }
        }
        clear_pending_exception(env);
    }

    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }

    clear_pending_exception(env);
    jclass runtime_cls = env->FindClass("java/lang/RuntimeException");
    if (runtime_cls != nullptr) {
        jmethodID rt_ctor = env->GetMethodID(runtime_cls, "<init>", "(Ljava/lang/String;)V");
        if (rt_ctor != nullptr) {
            jstring jmsg = new_jstring_from_utf8(env, message);
            if (jmsg != nullptr) {
                jobject rt_obj = env->NewObject(runtime_cls, rt_ctor, jmsg);
                env->DeleteLocalRef(jmsg);
                if (rt_obj != nullptr && !env->ExceptionCheck()) {
                    env->Throw(static_cast<jthrowable>(rt_obj));
                    env->DeleteLocalRef(rt_obj);
                    env->DeleteLocalRef(runtime_cls);
                    return;
                }
                if (rt_obj != nullptr) {
                    env->DeleteLocalRef(rt_obj);
                }
            }
        }
        clear_pending_exception(env);
        env->ThrowNew(runtime_cls, message.c_str());
        env->DeleteLocalRef(runtime_cls);
    } else {
        clear_pending_exception(env);
    }
}

void throw_invalid_use(JNIEnv* env, const char* message) {
    throw_aegon_exception(env, AEGON_ERR_INVALID_USE, message);
}

template <typename T>
T* from_handle(jlong handle) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(handle));
}

template <typename T>
jlong to_handle(T* ptr) {
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(ptr));
}

struct TokenCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_token_bytes_method = nullptr;
    bool stopped = false;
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

struct PackCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_progress_method = nullptr;
    bool cancelled = false;
    bool callback_threw = false;
    jthrowable pending_exception = nullptr;

    ~PackCallbackContext() {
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

static void default_log_trampoline(int32_t level, const char* line, void*) {
    if (line == nullptr) {
        return;
    }
    const int prio = (level == AEGON_LOG_WARN) ? ANDROID_LOG_WARN : ANDROID_LOG_INFO;
    __android_log_print(prio, AEGON_LOG_TAG, "%s", line);
}

static void aegon_log_trampoline(int32_t level, const char* line, void*) {
    std::shared_ptr<LogCallbackContext> ctx;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        ctx = g_log_ctx;
    }
    if (!ctx || ctx->callback_global_ref == nullptr || ctx->on_log_method == nullptr) {
        default_log_trampoline(level, line, nullptr);
        return;
    }
    JNIEnv* env = get_or_attach_env_tls();
    if (env == nullptr) {
        return;
    }
    jstring jline = new_jstring_from_cstr(env, line);
    if (jline == nullptr) {
        clear_pending_exception(env);
        return;
    }
    env->CallVoidMethod(
        ctx->callback_global_ref,
        ctx->on_log_method,
        static_cast<jint>(level),
        jline
    );
    env->DeleteLocalRef(jline);
    clear_pending_exception(env);
}

static void aegon_hardware_trampoline(const aegon_hardware_event* event, void* user) {
    if (event == nullptr || user == nullptr) {
        return;
    }
    const auto id = reinterpret_cast<uintptr_t>(user);
    std::shared_ptr<HardwareCallbackContext> ctx;
    {
        std::lock_guard<std::mutex> lock(g_hw_mutex);
        auto it = g_hw_ctx_by_id.find(id);
        if (it == g_hw_ctx_by_id.end()) {
            return;
        }
        ctx = it->second;
    }
    if (!ctx || ctx->callback_global_ref == nullptr || ctx->on_event_method == nullptr) {
        return;
    }
    JNIEnv* env = get_or_attach_env_tls();
    if (env == nullptr) {
        return;
    }
    env->CallVoidMethod(
        ctx->callback_global_ref,
        ctx->on_event_method,
        static_cast<jint>(event->type),
        static_cast<jint>(event->route),
        static_cast<jint>(event->reason),
        static_cast<jlong>(event->job),
        static_cast<jdouble>(event->waited_ms)
    );
    clear_pending_exception(env);
}

static int32_t aegon_token_trampoline(
    int32_t token_id,
    const char* piece_utf8,
    size_t piece_len,
    void* user_data
) {
    auto* ctx = static_cast<TokenCallbackContext*>(user_data);
    if (ctx == nullptr) {
        return 1;
    }
    if (ctx->stopped || ctx->callback_threw) {
        return 0;
    }
    if (ctx->callback_global_ref == nullptr || ctx->on_token_bytes_method == nullptr) {
        return 1;
    }

    ScopedJniAttach guard(ctx->jvm);
    JNIEnv* env = guard.env();
    if (env == nullptr) {
        AEGON_LOGE("Failed to acquire JNIEnv in token callback");
        return 0;
    }

    if (piece_len > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        piece_len = static_cast<size_t>(std::numeric_limits<jsize>::max());
    }
    const jsize jlen = static_cast<jsize>(piece_len);
    jbyteArray bytes = env->NewByteArray(jlen);
    if (bytes == nullptr) {
        if (env->ExceptionCheck()) {
            jthrowable exc = env->ExceptionOccurred();
            env->ExceptionClear();
            if (exc != nullptr) {
                ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
                env->DeleteLocalRef(exc);
            }
            ctx->callback_threw = true;
        }
        return 0;
    }

    if (jlen > 0 && piece_utf8 != nullptr) {
        env->SetByteArrayRegion(bytes, 0, jlen, reinterpret_cast<const jbyte*>(piece_utf8));
        if (env->ExceptionCheck()) {
            env->DeleteLocalRef(bytes);
            jthrowable exc = env->ExceptionOccurred();
            env->ExceptionClear();
            if (exc != nullptr) {
                ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
                env->DeleteLocalRef(exc);
            }
            ctx->callback_threw = true;
            return 0;
        }
    }

    const jboolean should_continue = env->CallBooleanMethod(
        ctx->callback_global_ref,
        ctx->on_token_bytes_method,
        static_cast<jint>(token_id),
        bytes
    );

    env->DeleteLocalRef(bytes);

    if (env->ExceptionCheck()) {
        jthrowable exc = env->ExceptionOccurred();
        env->ExceptionClear();
        if (exc != nullptr) {
            ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
            env->DeleteLocalRef(exc);
        }
        ctx->callback_threw = true;
        return 0;
    }

    if (!should_continue) {
        ctx->stopped = true;
        return 0;
    }
    return 1;
}

static int32_t aegon_pack_trampoline(
    float fraction,
    const char* stage,
    void* user_data
) {
    auto* ctx = static_cast<PackCallbackContext*>(user_data);
    if (ctx == nullptr || ctx->callback_global_ref == nullptr || ctx->on_progress_method == nullptr) {
        return 1;
    }
    if (ctx->cancelled || ctx->callback_threw) {
        return 0;
    }

    ScopedJniAttach guard(ctx->jvm);
    JNIEnv* env = guard.env();
    if (env == nullptr) {
        AEGON_LOGE("Failed to acquire JNIEnv in pack progress callback");
        return 0;
    }

    jstring stage_str = new_jstring_from_cstr(env, stage);
    if (stage_str == nullptr) {
        if (env->ExceptionCheck()) {
            jthrowable exc = env->ExceptionOccurred();
            env->ExceptionClear();
            if (exc != nullptr) {
                ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
                env->DeleteLocalRef(exc);
            }
            ctx->callback_threw = true;
        }
        return 0;
    }

    const jboolean should_continue = env->CallBooleanMethod(
        ctx->callback_global_ref,
        ctx->on_progress_method,
        static_cast<jfloat>(fraction),
        stage_str
    );

    env->DeleteLocalRef(stage_str);

    if (env->ExceptionCheck()) {
        jthrowable exc = env->ExceptionOccurred();
        env->ExceptionClear();
        if (exc != nullptr) {
            ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
            env->DeleteLocalRef(exc);
        }
        ctx->callback_threw = true;
        return 0;
    }

    if (!should_continue) {
        ctx->cancelled = true;
        return 0;
    }
    return 1;
}

}

bool extract_c_images(
    JNIEnv* env,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image,
    std::vector<std::vector<uint8_t>>& out_buffers,
    std::vector<aegon_image>& out_images
) {
    out_buffers.clear();
    out_images.clear();

    const jsize image_count = (images_rgb != nullptr) ? env->GetArrayLength(images_rgb) : 0;
    if (image_count < 0) {
        throw_invalid_use(env, "Invalid images array length");
        return false;
    }
    if (image_count == 0) {
        return true;
    }

    if (widths == nullptr || heights == nullptr || strides == nullptr || max_tokens_per_image == nullptr) {
        throw_invalid_use(env, "widths, heights, strides, and max_tokens_per_image must be non-null");
        return false;
    }
    if (env->GetArrayLength(widths) != image_count ||
        env->GetArrayLength(heights) != image_count ||
        env->GetArrayLength(strides) != image_count ||
        env->GetArrayLength(max_tokens_per_image) != image_count) {
        throw_invalid_use(env, "Image metadata array lengths must match images_rgb length");
        return false;
    }

    const auto count = static_cast<size_t>(image_count);
    std::vector<jint> w_vec(count);
    std::vector<jint> h_vec(count);
    std::vector<jint> s_vec(count);
    std::vector<jint> mt_vec(count);

    env->GetIntArrayRegion(widths, 0, image_count, w_vec.data());
    if (env->ExceptionCheck()) return false;
    env->GetIntArrayRegion(heights, 0, image_count, h_vec.data());
    if (env->ExceptionCheck()) return false;
    env->GetIntArrayRegion(strides, 0, image_count, s_vec.data());
    if (env->ExceptionCheck()) return false;
    env->GetIntArrayRegion(max_tokens_per_image, 0, image_count, mt_vec.data());
    if (env->ExceptionCheck()) return false;

    out_buffers.resize(count);
    out_images.resize(count);

    for (jsize i = 0; i < image_count; ++i) {
        const auto idx = static_cast<size_t>(i);
        const jint w = w_vec[idx];
        const jint h = h_vec[idx];
        const jint s = s_vec[idx];
        if (w <= 0 || h <= 0) {
            throw_invalid_use(env, "Image width and height must be positive");
            return false;
        }
        if (s < 0) {
            throw_invalid_use(env, "Image stride must be >= 0");
            return false;
        }

        const uint64_t row_bytes = static_cast<uint64_t>(w) * 3u;
        const uint64_t eff_stride = (s == 0) ? row_bytes : static_cast<uint64_t>(s);
        if (eff_stride < row_bytes) {
            throw_invalid_use(env, "Image stride must be 0 or >= width * 3");
            return false;
        }
        const uint64_t min_bytes = eff_stride * static_cast<uint64_t>(h - 1) + row_bytes;
        if (min_bytes > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
            throw_invalid_use(env, "Image byte size exceeds JNI limit");
            return false;
        }

        jobject obj = env->GetObjectArrayElement(images_rgb, i);
        if (env->ExceptionCheck()) {
            return false;
        }
        if (obj == nullptr) {
            throw_invalid_use(env, "Image pixel array element must be non-null");
            return false;
        }
        auto elem = static_cast<jbyteArray>(obj);
        const jsize byte_len = env->GetArrayLength(elem);
        if (byte_len < 0 || static_cast<uint64_t>(byte_len) < min_bytes) {
            env->DeleteLocalRef(elem);
            throw_invalid_use(env, "Image pixel array is smaller than required by dimensions and stride");
            return false;
        }

        out_buffers[idx].resize(static_cast<size_t>(byte_len));
        env->GetByteArrayRegion(
            elem,
            0,
            byte_len,
            reinterpret_cast<jbyte*>(out_buffers[idx].data())
        );
        env->DeleteLocalRef(elem);
        if (env->ExceptionCheck()) {
            return false;
        }

        out_images[idx].struct_size = sizeof(aegon_image);
        out_images[idx].rgb = out_buffers[idx].data();
        out_images[idx].width = static_cast<uint32_t>(w);
        out_images[idx].height = static_cast<uint32_t>(h);
        out_images[idx].stride = static_cast<uint32_t>(s);
        out_images[idx].max_tokens = mt_vec[idx] > 0 ? static_cast<uint32_t>(mt_vec[idx]) : 0u;
    }

    return true;
}

jobject make_native_result(JNIEnv* env, const aegon_result& res) {
    jclass cls = g_result_class;
    jmethodID ctor = g_result_ctor;
    jclass local_cls = nullptr;
    if (cls == nullptr || ctor == nullptr) {
        local_cls = env->FindClass(kResultClassName);
        if (local_cls != nullptr) {
            cls = local_cls;
            ctor = env->GetMethodID(local_cls, "<init>", kResultCtorSig);
        }
        if (cls == nullptr || ctor == nullptr) {
            clear_pending_exception(env);
            if (local_cls != nullptr) {
                env->DeleteLocalRef(local_cls);
            }
            throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing NativeResult constructor");
            return nullptr;
        }
    }
    jobject obj = env->NewObject(
        cls,
        ctor,
        static_cast<jlong>(res.job),
        static_cast<jint>(res.route),
        static_cast<jboolean>(res.fell_back != 0 ? JNI_TRUE : JNI_FALSE),
        static_cast<jint>(res.fallback_reason),
        static_cast<jdouble>(res.hardware_wait_ms),
        static_cast<jdouble>(res.first_output_ms),
        static_cast<jdouble>(res.total_ms),
        static_cast<jboolean>(res.stopped != 0 ? JNI_TRUE : JNI_FALSE),
        static_cast<jint>(res.prefill_tokens),
        static_cast<jdouble>(res.prefill_ms),
        static_cast<jint>(res.decode_tokens),
        static_cast<jdouble>(res.decode_ms),
        static_cast<jlong>(res.vtcm_bytes)
    );
    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }
    return obj;
}

jobject run_generate_common(
    JNIEnv* env,
    aegon_engine* engine,
    aegon_session* session,
    jbyteArray prompt_arr,
    jlong job,
    jint max_new_tokens,
    jint max_context_len,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed,
    jint speculative_mode,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image,
    jobject callback
) {
    if (prompt_arr == nullptr) {
        throw_invalid_use(env, "promptUtf8 must be non-null");
        return nullptr;
    }
    if (max_new_tokens < 0 || max_context_len < 0 || top_k < 0) {
        throw_invalid_use(env, "maxNewTokens, maxContextLen, and topK must be >= 0");
        return nullptr;
    }

    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_arr, prompt_bytes)) {
        return nullptr;
    }

    std::vector<std::vector<uint8_t>> image_buffers;
    std::vector<aegon_image> c_images;
    if (!extract_c_images(env, images_rgb, widths, heights, strides, max_tokens_per_image, image_buffers, c_images)) {
        return nullptr;
    }

    TokenCallbackContext cb_ctx;
    cb_ctx.jvm = g_jvm;
    if (callback != nullptr) {
        jmethodID method = g_raw_token_method;
        if (method == nullptr) {
            jclass cb_cls = env->FindClass(kRawTokenClassName);
            if (cb_cls != nullptr) {
                method = env->GetMethodID(cb_cls, "onTokenBytes", kRawTokenSig);
                env->DeleteLocalRef(cb_cls);
            }
            if (method == nullptr) {
                clear_pending_exception(env);
                throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing RawTokenCallback.onTokenBytes");
                return nullptr;
            }
        }
        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        cb_ctx.on_token_bytes_method = method;
    }

    aegon_generate_params params{};
    aegon_generate_params_init(&params, sizeof(params));
    params.prompt = prompt_bytes.empty() ? "" : prompt_bytes.data();
    params.prompt_len = prompt_bytes.size();
    params.listener = (callback != nullptr) ? aegon_token_trampoline : nullptr;
    params.listener_user = (callback != nullptr) ? &cb_ctx : nullptr;
    params.job = static_cast<int64_t>(job);
    params.max_new_tokens = static_cast<uint32_t>(max_new_tokens);
    params.max_context_len = static_cast<uint32_t>(max_context_len);
    params.temperature = static_cast<float>(temperature);
    params.top_p = static_cast<float>(top_p);
    params.top_k = static_cast<uint32_t>(top_k);
    params.seed = static_cast<uint64_t>(seed);
    params.speculative_mode = static_cast<uint32_t>(speculative_mode);
    params.images = c_images.empty() ? nullptr : c_images.data();
    params.image_count = c_images.size();

    aegon_result result{};
    result.struct_size = sizeof(result);

    const aegon_status status = (session != nullptr)
        ? aegon_session_generate(session, &params, &result)
        : aegon_generate(engine, &params, &result);

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return nullptr;
    }

    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, session != nullptr ? "aegon_session_generate failed" : "aegon_generate failed");
        return nullptr;
    }

    return make_native_result(env, result);
}

void remove_hw_listener_for_engine(jlong engine_ptr) {
    std::lock_guard<std::mutex> lock(g_hw_mutex);
    auto id_it = g_hw_id_by_engine.find(engine_ptr);
    if (id_it != g_hw_id_by_engine.end()) {
        g_hw_ctx_by_id.erase(id_it->second);
        g_hw_id_by_engine.erase(id_it);
    }
}

}

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
    g_jvm = vm;

    if (pthread_key_create(&g_detach_key, detach_current_thread_destructor) == 0) {
        g_detach_key_ready.store(true, std::memory_order_release);
    }

    JNIEnv* env = nullptr;
    if (vm == nullptr || vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK || env == nullptr) {
        return JNI_ERR;
    }

    if (jclass str_cls = env->FindClass("java/lang/String")) {
        g_string_class = static_cast<jclass>(env->NewGlobalRef(str_cls));
        g_string_bytes_charset_ctor = env->GetMethodID(str_cls, "<init>", "([BLjava/nio/charset/Charset;)V");
        env->DeleteLocalRef(str_cls);
    }
    clear_pending_exception(env);

    if (jclass sc_cls = env->FindClass("java/nio/charset/StandardCharsets")) {
        jfieldID utf8_fid = env->GetStaticFieldID(sc_cls, "UTF_8", "Ljava/nio/charset/Charset;");
        if (utf8_fid != nullptr) {
            if (jobject utf8_obj = env->GetStaticObjectField(sc_cls, utf8_fid)) {
                g_utf8_charset = env->NewGlobalRef(utf8_obj);
                env->DeleteLocalRef(utf8_obj);
            }
        }
        env->DeleteLocalRef(sc_cls);
    }
    clear_pending_exception(env);

    if (jclass exc_cls = env->FindClass(kExceptionClassName)) {
        g_exception_class = static_cast<jclass>(env->NewGlobalRef(exc_cls));
        g_exception_factory = env->GetStaticMethodID(exc_cls, "fromNativeStatus", kExceptionFactorySig);
        env->DeleteLocalRef(exc_cls);
    }
    clear_pending_exception(env);

    if (jclass info_cls = env->FindClass(kModelInfoClassName)) {
        g_model_info_class = static_cast<jclass>(env->NewGlobalRef(info_cls));
        g_model_info_ctor = env->GetMethodID(info_cls, "<init>", kModelInfoCtorSig);
        env->DeleteLocalRef(info_cls);
    }
    clear_pending_exception(env);

    if (jclass res_cls = env->FindClass(kResultClassName)) {
        g_result_class = static_cast<jclass>(env->NewGlobalRef(res_cls));
        g_result_ctor = env->GetMethodID(res_cls, "<init>", kResultCtorSig);
        env->DeleteLocalRef(res_cls);
    }
    clear_pending_exception(env);

    if (jclass stats_cls = env->FindClass(kStatsClassName)) {
        g_stats_class = static_cast<jclass>(env->NewGlobalRef(stats_cls));
        g_stats_ctor = env->GetMethodID(stats_cls, "<init>", kStatsCtorSig);
        env->DeleteLocalRef(stats_cls);
    }
    clear_pending_exception(env);

    if (jclass spec_cls = env->FindClass(kSpecStatsClassName)) {
        g_spec_stats_class = static_cast<jclass>(env->NewGlobalRef(spec_cls));
        g_spec_stats_ctor = env->GetMethodID(spec_cls, "<init>", kSpecStatsCtorSig);
        env->DeleteLocalRef(spec_cls);
    }
    clear_pending_exception(env);

    if (jclass vstats_cls = env->FindClass(kVisionStatsClassName)) {
        g_vision_stats_class = static_cast<jclass>(env->NewGlobalRef(vstats_cls));
        g_vision_stats_ctor = env->GetMethodID(vstats_cls, "<init>", kVisionStatsCtorSig);
        env->DeleteLocalRef(vstats_cls);
    }
    clear_pending_exception(env);

    if (jclass token_cls = env->FindClass(kRawTokenClassName)) {
        g_raw_token_class = static_cast<jclass>(env->NewGlobalRef(token_cls));
        g_raw_token_method = env->GetMethodID(token_cls, "onTokenBytes", kRawTokenSig);
        env->DeleteLocalRef(token_cls);
    }
    clear_pending_exception(env);

    if (jclass hw_cls = env->FindClass(kRawHardwareClassName)) {
        g_raw_hardware_class = static_cast<jclass>(env->NewGlobalRef(hw_cls));
        g_raw_hardware_method = env->GetMethodID(hw_cls, "onRawHardwareEvent", kRawHardwareSig);
        env->DeleteLocalRef(hw_cls);
    }
    clear_pending_exception(env);

    if (jclass log_cls = env->FindClass(kRawLogClassName)) {
        g_raw_log_class = static_cast<jclass>(env->NewGlobalRef(log_cls));
        g_raw_log_method = env->GetMethodID(log_cls, "onRawLog", kRawLogSig);
        env->DeleteLocalRef(log_cls);
    }
    clear_pending_exception(env);

    if (jclass pack_cls = env->FindClass(kPackProgressClassName)) {
        g_pack_progress_class = static_cast<jclass>(env->NewGlobalRef(pack_cls));
        g_pack_progress_method = env->GetMethodID(pack_cls, "onProgress", kPackProgressSig);
        env->DeleteLocalRef(pack_cls);
    }
    clear_pending_exception(env);

    aegon_log_set(default_log_trampoline, nullptr);

    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void*) {
    aegon_log_set(nullptr, nullptr);
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_log_ctx.reset();
    }
    {
        std::lock_guard<std::mutex> lock(g_hw_mutex);
        g_hw_id_by_engine.clear();
        g_hw_ctx_by_id.clear();
    }

    JNIEnv* env = nullptr;
    if (vm != nullptr && vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK && env != nullptr) {
        if (g_string_class != nullptr) {
            env->DeleteGlobalRef(g_string_class);
            g_string_class = nullptr;
            g_string_bytes_charset_ctor = nullptr;
        }
        if (g_utf8_charset != nullptr) {
            env->DeleteGlobalRef(g_utf8_charset);
            g_utf8_charset = nullptr;
        }
        if (g_exception_class != nullptr) {
            env->DeleteGlobalRef(g_exception_class);
            g_exception_class = nullptr;
            g_exception_factory = nullptr;
        }
        if (g_model_info_class != nullptr) {
            env->DeleteGlobalRef(g_model_info_class);
            g_model_info_class = nullptr;
            g_model_info_ctor = nullptr;
        }
        if (g_result_class != nullptr) {
            env->DeleteGlobalRef(g_result_class);
            g_result_class = nullptr;
            g_result_ctor = nullptr;
        }
        if (g_stats_class != nullptr) {
            env->DeleteGlobalRef(g_stats_class);
            g_stats_class = nullptr;
            g_stats_ctor = nullptr;
        }
        if (g_spec_stats_class != nullptr) {
            env->DeleteGlobalRef(g_spec_stats_class);
            g_spec_stats_class = nullptr;
            g_spec_stats_ctor = nullptr;
        }
        if (g_vision_stats_class != nullptr) {
            env->DeleteGlobalRef(g_vision_stats_class);
            g_vision_stats_class = nullptr;
            g_vision_stats_ctor = nullptr;
        }
        if (g_raw_token_class != nullptr) {
            env->DeleteGlobalRef(g_raw_token_class);
            g_raw_token_class = nullptr;
            g_raw_token_method = nullptr;
        }
        if (g_raw_hardware_class != nullptr) {
            env->DeleteGlobalRef(g_raw_hardware_class);
            g_raw_hardware_class = nullptr;
            g_raw_hardware_method = nullptr;
        }
        if (g_raw_log_class != nullptr) {
            env->DeleteGlobalRef(g_raw_log_class);
            g_raw_log_class = nullptr;
            g_raw_log_method = nullptr;
        }
        if (g_pack_progress_class != nullptr) {
            env->DeleteGlobalRef(g_pack_progress_class);
            g_pack_progress_class = nullptr;
            g_pack_progress_method = nullptr;
        }
    }

    if (g_detach_key_ready.exchange(false, std::memory_order_acq_rel)) {
        pthread_key_delete(g_detach_key);
    }
    g_jvm = nullptr;
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeAbiVersion(JNIEnv*, jclass) {
    return static_cast<jint>(aegon_abi_version());
}

JNIEXPORT jstring JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeStatusName(
    JNIEnv* env,
    jclass,
    jint status
) {
    const char* name = aegon_status_name(static_cast<aegon_status>(status));
    return new_jstring_from_cstr(env, name != nullptr ? name : "UNKNOWN");
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeLogSet(
    JNIEnv* env,
    jclass,
    jobject callback
) {
    if (callback == nullptr) {
        aegon_log_set(default_log_trampoline, nullptr);
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_log_ctx.reset();
        return;
    }
    jmethodID method = g_raw_log_method;
    if (method == nullptr) {
        jclass log_cls = env->FindClass(kRawLogClassName);
        if (log_cls != nullptr) {
            method = env->GetMethodID(log_cls, "onRawLog", kRawLogSig);
            env->DeleteLocalRef(log_cls);
        }
        if (method == nullptr) {
            clear_pending_exception(env);
            return;
        }
    }
    auto ctx = std::make_shared<LogCallbackContext>();
    ctx->jvm = g_jvm;
    ctx->callback_global_ref = env->NewGlobalRef(callback);
    ctx->on_log_method = method;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_log_ctx = std::move(ctx);
    }
    aegon_log_set(aegon_log_trampoline, nullptr);
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeVerifyModel(
    JNIEnv* env,
    jclass,
    jstring model_path
) {
    if (model_path == nullptr) {
        throw_invalid_use(env, "modelPath must be non-null");
        return;
    }
    std::string path_utf8;
    if (!copy_jstring_utf8(env, model_path, path_utf8)) {
        return;
    }
    const aegon_status status = aegon_verify_model(path_utf8.c_str());
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_verify_model failed");
    }
}

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeLoad(
    JNIEnv* env,
    jclass,
    jstring model_path,
    jint route,
    jint threads,
    jboolean low_priority,
    jint npu_wait_ms,
    jint skip_routes,
    jstring dsp_lib_dir,
    jstring vk_cache_path,
    jint max_context_len,
    jint speculative_mode,
    jint moe_top_k
) {
    if (model_path == nullptr) {
        throw_invalid_use(env, "modelPath must be non-null");
        return 0;
    }
    if (threads < 0 || npu_wait_ms < 0 || max_context_len < 0 || moe_top_k < 0) {
        throw_invalid_use(env, "threads, npuWaitMs, maxContextLen, and moeTopK must be >= 0");
        return 0;
    }

    std::string model_utf8;
    if (!copy_jstring_utf8(env, model_path, model_utf8)) {
        return 0;
    }
    std::string dsp_utf8;
    const char* dsp_ptr = nullptr;
    if (dsp_lib_dir != nullptr) {
        if (!copy_jstring_utf8(env, dsp_lib_dir, dsp_utf8)) {
            return 0;
        }
        if (!dsp_utf8.empty()) {
            dsp_ptr = dsp_utf8.c_str();
        }
    }
    std::string vk_utf8;
    const char* vk_ptr = nullptr;
    if (vk_cache_path != nullptr) {
        if (!copy_jstring_utf8(env, vk_cache_path, vk_utf8)) {
            return 0;
        }
        if (!vk_utf8.empty()) {
            vk_ptr = vk_utf8.c_str();
        }
    }

    aegon_options opts{};
    aegon_options_init(&opts, sizeof(opts));
    opts.model_path = model_utf8.c_str();
    opts.route = static_cast<aegon_route>(route);
    opts.threads = static_cast<int32_t>(threads);
    opts.low_priority = low_priority ? 1 : 0;
    opts.npu_wait_ms = static_cast<int32_t>(npu_wait_ms);
    opts.dsp_lib_dir = dsp_ptr;
    opts.vk_cache_path = vk_ptr;
    opts.max_context_len = static_cast<uint32_t>(max_context_len);
    opts.speculative_mode = static_cast<uint32_t>(speculative_mode);
    opts.moe_top_k = static_cast<uint32_t>(moe_top_k);
    opts.skip_routes = static_cast<int32_t>(skip_routes);

    aegon_engine* engine = nullptr;
    const aegon_status status = aegon_load(&opts, &engine);
    if (status != AEGON_OK || engine == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_INTERNAL, "aegon_load failed");
        return 0;
    }
    return to_handle(engine);
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeUnload(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        return;
    }
    aegon_engine* engine = from_handle<aegon_engine>(engine_ptr);
    aegon_hardware_listener_set(engine, nullptr, nullptr);
    aegon_unload(engine);
    remove_hw_listener_for_engine(engine_ptr);
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetModelInfo(
    JNIEnv* env,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return nullptr;
    }
    aegon_model_info info{};
    info.struct_size = sizeof(info);
    const aegon_status status = aegon_get_model_info(from_handle<aegon_engine>(engine_ptr), &info);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_get_model_info failed");
        return nullptr;
    }

    jclass cls = g_model_info_class;
    jmethodID ctor = g_model_info_ctor;
    jclass local_cls = nullptr;
    if (cls == nullptr || ctor == nullptr) {
        local_cls = env->FindClass(kModelInfoClassName);
        if (local_cls != nullptr) {
            cls = local_cls;
            ctor = env->GetMethodID(local_cls, "<init>", kModelInfoCtorSig);
        }
        if (cls == nullptr || ctor == nullptr) {
            clear_pending_exception(env);
            if (local_cls != nullptr) {
                env->DeleteLocalRef(local_cls);
            }
            throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing NativeModelInfo constructor");
            return nullptr;
        }
    }

    jstring jid = new_jstring_from_cstr(env, info.id);
    jstring jname = new_jstring_from_cstr(env, info.name);
    jstring jfamily = new_jstring_from_cstr(env, info.family);
    jstring jlicense = new_jstring_from_cstr(env, info.license);

    jobject obj = nullptr;
    if (jid != nullptr && jname != nullptr && jfamily != nullptr && jlicense != nullptr) {
        obj = env->NewObject(
            cls,
            ctor,
            jid,
            jname,
            jfamily,
            jlicense,
            static_cast<jlong>(info.memory_bytes),
            static_cast<jint>(info.route),
            static_cast<jint>(info.max_context_len),
            static_cast<jint>(info.vocab_size),
            static_cast<jboolean>(info.has_vision != 0 ? JNI_TRUE : JNI_FALSE),
            static_cast<jboolean>(info.is_moe != 0 ? JNI_TRUE : JNI_FALSE),
            static_cast<jint>(info.max_loops),
            static_cast<jlong>(info.vtcm_bytes)
        );
    }

    if (jid != nullptr) env->DeleteLocalRef(jid);
    if (jname != nullptr) env->DeleteLocalRef(jname);
    if (jfamily != nullptr) env->DeleteLocalRef(jfamily);
    if (jlicense != nullptr) env->DeleteLocalRef(jlicense);
    if (local_cls != nullptr) env->DeleteLocalRef(local_cls);
    return obj;
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetRoute(
    JNIEnv* env,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return static_cast<jint>(AEGON_ROUTE_CPU);
    }
    return static_cast<jint>(aegon_active_route(from_handle<aegon_engine>(engine_ptr)));
}

JNIEXPORT jboolean JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeIsYielded(
    JNIEnv* env,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return JNI_FALSE;
    }
    return aegon_is_hardware_yielded(from_handle<aegon_engine>(engine_ptr)) != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGenerate(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jbyteArray prompt_utf8,
    jlong job,
    jint max_new_tokens,
    jint max_context_len,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed,
    jint speculative_mode,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image,
    jobject callback
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return nullptr;
    }
    return run_generate_common(
        env,
        from_handle<aegon_engine>(engine_ptr),
        nullptr,
        prompt_utf8,
        job,
        max_new_tokens,
        max_context_len,
        temperature,
        top_p,
        top_k,
        seed,
        speculative_mode,
        images_rgb,
        widths,
        heights,
        strides,
        max_tokens_per_image,
        callback
    );
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeCancel(
    JNIEnv*,
    jclass,
    jlong engine_ptr,
    jlong job
) {
    if (engine_ptr == 0) {
        return;
    }
    aegon_cancel(from_handle<aegon_engine>(engine_ptr), static_cast<int64_t>(job));
}

JNIEXPORT jboolean JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeYield(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jint timeout_ms
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return JNI_FALSE;
    }
    if (timeout_ms < 0) {
        throw_invalid_use(env, "timeoutMs must be >= 0");
        return JNI_FALSE;
    }
    const aegon_status status = aegon_yield(from_handle<aegon_engine>(engine_ptr), static_cast<int32_t>(timeout_ms));
    if (status == AEGON_OK) {
        return JNI_TRUE;
    }
    if (status == AEGON_ERR_TIMEOUT) {
        return JNI_FALSE;
    }
    throw_aegon_exception(env, status, "aegon_yield failed");
    return JNI_FALSE;
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeResume(
    JNIEnv* env,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return;
    }
    const aegon_status status = aegon_resume(from_handle<aegon_engine>(engine_ptr));
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_resume failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSetHardwareListener(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jobject callback
) {
    if (engine_ptr == 0) {
        return;
    }
    aegon_engine* engine = from_handle<aegon_engine>(engine_ptr);
    if (callback == nullptr) {
        aegon_hardware_listener_set(engine, nullptr, nullptr);
        remove_hw_listener_for_engine(engine_ptr);
        return;
    }

    jmethodID method = g_raw_hardware_method;
    if (method == nullptr) {
        jclass hw_cls = env->FindClass(kRawHardwareClassName);
        if (hw_cls != nullptr) {
            method = env->GetMethodID(hw_cls, "onRawHardwareEvent", kRawHardwareSig);
            env->DeleteLocalRef(hw_cls);
        }
        if (method == nullptr) {
            clear_pending_exception(env);
            return;
        }
    }

    auto ctx = std::make_shared<HardwareCallbackContext>();
    ctx->jvm = g_jvm;
    ctx->callback_global_ref = env->NewGlobalRef(callback);
    ctx->on_event_method = method;

    const uintptr_t new_id = g_next_hw_id.fetch_add(1, std::memory_order_relaxed);
    uintptr_t old_id = 0;
    {
        std::lock_guard<std::mutex> lock(g_hw_mutex);
        auto it = g_hw_id_by_engine.find(engine_ptr);
        if (it != g_hw_id_by_engine.end()) {
            old_id = it->second;
            it->second = new_id;
        } else {
            g_hw_id_by_engine.emplace(engine_ptr, new_id);
        }
        g_hw_ctx_by_id.emplace(new_id, std::move(ctx));
    }

    aegon_hardware_listener_set(engine, aegon_hardware_trampoline, reinterpret_cast<void*>(new_id));

    if (old_id != 0) {
        std::lock_guard<std::mutex> lock(g_hw_mutex);
        g_hw_ctx_by_id.erase(old_id);
    }
}

JNIEXPORT jboolean JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeModelHasVision(
    JNIEnv* env,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return JNI_FALSE;
    }
    return aegon_model_has_vision(from_handle<aegon_engine>(engine_ptr)) != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeModelMaxContext(
    JNIEnv* env,
    jclass,
    jint route,
    jstring model_path
) {
    if (model_path == nullptr) {
        throw_invalid_use(env, "modelPath must be non-null");
        return 0;
    }
    std::string path_utf8;
    if (!copy_jstring_utf8(env, model_path, path_utf8)) {
        return 0;
    }
    uint32_t max_ctx = 0;
    const aegon_status status = aegon_model_max_context(
        static_cast<aegon_route>(route),
        path_utf8.c_str(),
        &max_ctx
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_model_max_context failed");
        return 0;
    }
    return static_cast<jint>(std::min<uint32_t>(max_ctx, static_cast<uint32_t>(std::numeric_limits<jint>::max())));
}

JNIEXPORT jintArray JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeTokenize(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jbyteArray text_arr,
    jboolean add_bos
) {
    if (engine_ptr == 0 || text_arr == nullptr) {
        throw_invalid_use(env, "enginePtr and textUtf8 must be non-null");
        return nullptr;
    }
    std::vector<char> text_bytes;
    if (!copy_jbytearray(env, text_arr, text_bytes)) {
        return nullptr;
    }

    const aegon_engine* engine = from_handle<aegon_engine>(engine_ptr);
    const char* text_ptr = text_bytes.empty() ? "" : text_bytes.data();
    size_t token_count = 0;

    aegon_status status = aegon_tokenize(
        engine,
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
        throw_aegon_exception(env, AEGON_ERR_OUT_OF_MEMORY, "Token count exceeds JNI array limit");
        return nullptr;
    }

    std::vector<int32_t> tokens(token_count);
    if (token_count > 0) {
        size_t written = 0;
        status = aegon_tokenize(
            engine,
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

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeTrimMemory(
    JNIEnv*,
    jclass,
    jint level
) {
    return static_cast<jlong>(aegon_trim_memory(static_cast<int32_t>(level)));
}

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionCreate(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jint max_context_len,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed,
    jint speculative_mode
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "enginePtr must be non-null");
        return 0;
    }
    if (max_context_len < 0 || top_k < 0) {
        throw_invalid_use(env, "maxContextLen and topK must be >= 0");
        return 0;
    }

    aegon_session_opts opts{};
    aegon_session_opts_init(&opts, sizeof(opts));
    opts.max_context_len = static_cast<uint32_t>(max_context_len);
    opts.temperature = static_cast<float>(temperature);
    opts.top_p = static_cast<float>(top_p);
    opts.top_k = static_cast<uint32_t>(top_k);
    opts.seed = static_cast<uint64_t>(seed);
    opts.speculative_mode = static_cast<uint32_t>(speculative_mode);

    aegon_session* session = nullptr;
    const aegon_status status = aegon_session_create(
        from_handle<aegon_engine>(engine_ptr),
        &opts,
        &session
    );
    if (status != AEGON_OK || session == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_INTERNAL, "aegon_session_create failed");
        return 0;
    }
    return to_handle(session);
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionDestroy(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        return;
    }
    aegon_session_destroy(from_handle<aegon_session>(session_ptr));
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionReset(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return;
    }
    aegon_session_reset(from_handle<aegon_session>(session_ptr));
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionMaxContext(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return 0;
    }
    const uint32_t max_ctx = aegon_session_max_context(from_handle<aegon_session>(session_ptr));
    return static_cast<jint>(std::min<uint32_t>(max_ctx, static_cast<uint32_t>(std::numeric_limits<jint>::max())));
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionSetSampling(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return;
    }
    if (top_k < 0) {
        throw_invalid_use(env, "topK must be >= 0");
        return;
    }
    const aegon_status status = aegon_session_set_sampling(
        from_handle<aegon_session>(session_ptr),
        static_cast<float>(temperature),
        static_cast<float>(top_p),
        static_cast<uint32_t>(top_k),
        static_cast<uint64_t>(seed)
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_sampling failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionPrefill(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jintArray tokens_arr
) {
    if (session_ptr == 0 || tokens_arr == nullptr) {
        throw_invalid_use(env, "sessionPtr and tokens must be non-null");
        return;
    }
    const jsize len = env->GetArrayLength(tokens_arr);
    if (len < 0) {
        throw_invalid_use(env, "Invalid tokens array length");
        return;
    }
    std::vector<int32_t> tokens(static_cast<size_t>(len));
    if (len > 0) {
        env->GetIntArrayRegion(tokens_arr, 0, len, reinterpret_cast<jint*>(tokens.data()));
        if (env->ExceptionCheck()) {
            return;
        }
    }
    const aegon_status status = aegon_session_prefill(
        from_handle<aegon_session>(session_ptr),
        tokens.data(),
        tokens.size()
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_prefill failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionPrefillMultimodal(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jbyteArray prompt_arr,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image
) {
    if (session_ptr == 0 || prompt_arr == nullptr) {
        throw_invalid_use(env, "sessionPtr and promptUtf8 must be non-null");
        return;
    }
    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_arr, prompt_bytes)) {
        return;
    }
    std::vector<std::vector<uint8_t>> image_buffers;
    std::vector<aegon_image> c_images;
    if (!extract_c_images(env, images_rgb, widths, heights, strides, max_tokens_per_image, image_buffers, c_images)) {
        return;
    }
    const aegon_status status = aegon_session_prefill_multimodal(
        from_handle<aegon_session>(session_ptr),
        prompt_bytes.empty() ? "" : prompt_bytes.data(),
        prompt_bytes.size(),
        c_images.empty() ? nullptr : c_images.data(),
        c_images.size()
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_prefill_multimodal failed");
    }
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionDecodeStep(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return -1;
    }
    int32_t next_token = 0;
    const aegon_status status = aegon_session_decode_step(from_handle<aegon_session>(session_ptr), &next_token);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_decode_step failed");
        return -1;
    }
    return static_cast<jint>(next_token);
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionGenerate(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jlong job,
    jint max_new_tokens,
    jint max_context_len,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed,
    jint speculative_mode,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image,
    jobject callback
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return nullptr;
    }
    return run_generate_common(
        env,
        nullptr,
        from_handle<aegon_session>(session_ptr),
        prompt_utf8,
        job,
        max_new_tokens,
        max_context_len,
        temperature,
        top_p,
        top_k,
        seed,
        speculative_mode,
        images_rgb,
        widths,
        heights,
        strides,
        max_tokens_per_image,
        callback
    );
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionGetStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return nullptr;
    }
    aegon_stats stats{};
    stats.struct_size = sizeof(stats);
    const aegon_status status = aegon_session_get_stats(from_handle<aegon_session>(session_ptr), &stats);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_stats failed");
        return nullptr;
    }

    jclass cls = g_stats_class;
    jmethodID ctor = g_stats_ctor;
    jclass local_cls = nullptr;
    if (cls == nullptr || ctor == nullptr) {
        local_cls = env->FindClass(kStatsClassName);
        if (local_cls != nullptr) {
            cls = local_cls;
            ctor = env->GetMethodID(local_cls, "<init>", kStatsCtorSig);
        }
        if (cls == nullptr || ctor == nullptr) {
            clear_pending_exception(env);
            if (local_cls != nullptr) {
                env->DeleteLocalRef(local_cls);
            }
            throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing NativeStats constructor");
            return nullptr;
        }
    }

    jobject obj = env->NewObject(
        cls,
        ctor,
        static_cast<jint>(stats.route),
        static_cast<jint>(stats.prefill_tokens),
        static_cast<jdouble>(stats.prefill_ms),
        static_cast<jint>(stats.decode_tokens),
        static_cast<jdouble>(stats.decode_ms),
        static_cast<jlong>(stats.vtcm_bytes)
    );
    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }
    return obj;
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionSetDraftModel(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jstring draft_dir
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return;
    }
    std::string dir_utf8;
    const char* dir_ptr = nullptr;
    if (draft_dir != nullptr) {
        if (!copy_jstring_utf8(env, draft_dir, dir_utf8)) {
            return;
        }
        if (!dir_utf8.empty()) {
            dir_ptr = dir_utf8.c_str();
        }
    }
    const aegon_status status = aegon_session_set_draft_model(from_handle<aegon_session>(session_ptr), dir_ptr);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_draft_model failed");
    }
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionGetSpecStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return nullptr;
    }
    aegon_spec_stats stats{};
    stats.struct_size = sizeof(stats);
    const aegon_status status = aegon_session_get_spec_stats(from_handle<aegon_session>(session_ptr), &stats);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_spec_stats failed");
        return nullptr;
    }

    jclass cls = g_spec_stats_class;
    jmethodID ctor = g_spec_stats_ctor;
    jclass local_cls = nullptr;
    if (cls == nullptr || ctor == nullptr) {
        local_cls = env->FindClass(kSpecStatsClassName);
        if (local_cls != nullptr) {
            cls = local_cls;
            ctor = env->GetMethodID(local_cls, "<init>", kSpecStatsCtorSig);
        }
        if (cls == nullptr || ctor == nullptr) {
            clear_pending_exception(env);
            if (local_cls != nullptr) {
                env->DeleteLocalRef(local_cls);
            }
            throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing NativeSpecStats constructor");
            return nullptr;
        }
    }

    jobject obj = env->NewObject(
        cls,
        ctor,
        static_cast<jlong>(stats.ngram_rounds),
        static_cast<jlong>(stats.ngram_drafted),
        static_cast<jlong>(stats.ngram_accepted),
        static_cast<jlong>(stats.mtp_rounds),
        static_cast<jlong>(stats.mtp_drafted),
        static_cast<jlong>(stats.mtp_accepted),
        static_cast<jlong>(stats.plain_steps),
        static_cast<jdouble>(stats.draft_ms),
        static_cast<jdouble>(stats.verify_ms),
        static_cast<jdouble>(stats.plain_ms)
    );
    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }
    return obj;
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionGetVisionStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return nullptr;
    }
    aegon_vision_stats stats{};
    stats.struct_size = sizeof(stats);
    const aegon_status status = aegon_session_get_vision_stats(from_handle<aegon_session>(session_ptr), &stats);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_vision_stats failed");
        return nullptr;
    }

    jclass cls = g_vision_stats_class;
    jmethodID ctor = g_vision_stats_ctor;
    jclass local_cls = nullptr;
    if (cls == nullptr || ctor == nullptr) {
        local_cls = env->FindClass(kVisionStatsClassName);
        if (local_cls != nullptr) {
            cls = local_cls;
            ctor = env->GetMethodID(local_cls, "<init>", kVisionStatsCtorSig);
        }
        if (cls == nullptr || ctor == nullptr) {
            clear_pending_exception(env);
            if (local_cls != nullptr) {
                env->DeleteLocalRef(local_cls);
            }
            throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing NativeVisionStats constructor");
            return nullptr;
        }
    }

    jobject obj = env->NewObject(
        cls,
        ctor,
        static_cast<jint>(stats.images),
        static_cast<jint>(stats.image_tokens),
        static_cast<jdouble>(stats.encode_ms),
        static_cast<jdouble>(stats.load_ms),
        static_cast<jint>(stats.encoder_route)
    );
    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }
    return obj;
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionSetLoops(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jint loops,
    jboolean share_attention_cache
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return;
    }
    const aegon_status status = aegon_session_set_loops(
        from_handle<aegon_session>(session_ptr),
        static_cast<uint32_t>(loops),
        share_attention_cache ? 1 : 0
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_loops failed");
    }
}

JNIEXPORT jintArray JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionGetLoops(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "sessionPtr must be non-null");
        return nullptr;
    }
    uint32_t loops = 0;
    uint32_t max_loops = 0;
    const aegon_status status = aegon_session_get_loops(
        from_handle<aegon_session>(session_ptr),
        &loops,
        &max_loops
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_loops failed");
        return nullptr;
    }
    jintArray result = env->NewIntArray(2);
    if (result == nullptr) {
        return nullptr;
    }
    const jint pair[2] = {static_cast<jint>(loops), static_cast<jint>(max_loops)};
    env->SetIntArrayRegion(result, 0, 2, pair);
    return result;
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativePackFile(
    JNIEnv* env,
    jclass,
    jstring input_path,
    jstring output_path,
    jint profile,
    jobject callback
) {
    if (input_path == nullptr || output_path == nullptr) {
        throw_invalid_use(env, "inputPath and outputPath must be non-null");
        return;
    }
    std::string input_utf8;
    std::string output_utf8;
    if (!copy_jstring_utf8(env, input_path, input_utf8) ||
        !copy_jstring_utf8(env, output_path, output_utf8)) {
        return;
    }

    PackCallbackContext cb_ctx;
    cb_ctx.jvm = g_jvm;
    if (callback != nullptr) {
        jmethodID method = g_pack_progress_method;
        if (method == nullptr) {
            jclass pack_cls = env->FindClass(kPackProgressClassName);
            if (pack_cls != nullptr) {
                method = env->GetMethodID(pack_cls, "onProgress", kPackProgressSig);
                env->DeleteLocalRef(pack_cls);
            }
            if (method == nullptr) {
                clear_pending_exception(env);
                throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing AegonPackProgressCallback.onProgress");
                return;
            }
        }
        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        cb_ctx.on_progress_method = method;
    }

    const aegon_status status = aegon_pack_file(
        input_utf8.c_str(),
        output_utf8.c_str(),
        static_cast<aegon_pack_profile>(profile),
        (callback != nullptr) ? aegon_pack_trampoline : nullptr,
        (callback != nullptr) ? &cb_ctx : nullptr
    );

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return;
    }
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_pack_file failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativePackFileWithVision(
    JNIEnv* env,
    jclass,
    jstring input_path,
    jstring vision_path,
    jstring output_path,
    jint profile,
    jobject callback
) {
    if (input_path == nullptr || output_path == nullptr) {
        throw_invalid_use(env, "inputPath and outputPath must be non-null");
        return;
    }
    std::string input_utf8;
    std::string output_utf8;
    if (!copy_jstring_utf8(env, input_path, input_utf8) ||
        !copy_jstring_utf8(env, output_path, output_utf8)) {
        return;
    }
    std::string vision_utf8;
    const char* vision_ptr = nullptr;
    if (vision_path != nullptr) {
        if (!copy_jstring_utf8(env, vision_path, vision_utf8)) {
            return;
        }
        if (!vision_utf8.empty()) {
            vision_ptr = vision_utf8.c_str();
        }
    }

    PackCallbackContext cb_ctx;
    cb_ctx.jvm = g_jvm;
    if (callback != nullptr) {
        jmethodID method = g_pack_progress_method;
        if (method == nullptr) {
            jclass pack_cls = env->FindClass(kPackProgressClassName);
            if (pack_cls != nullptr) {
                method = env->GetMethodID(pack_cls, "onProgress", kPackProgressSig);
                env->DeleteLocalRef(pack_cls);
            }
            if (method == nullptr) {
                clear_pending_exception(env);
                throw_aegon_exception(env, AEGON_ERR_INTERNAL, "Missing AegonPackProgressCallback.onProgress");
                return;
            }
        }
        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        cb_ctx.on_progress_method = method;
    }

    const aegon_status status = aegon_pack_file_with_vision(
        input_utf8.c_str(),
        vision_ptr,
        output_utf8.c_str(),
        static_cast<aegon_pack_profile>(profile),
        (callback != nullptr) ? aegon_pack_trampoline : nullptr,
        (callback != nullptr) ? &cb_ctx : nullptr
    );

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return;
    }
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_pack_file_with_vision failed");
    }
}

}
