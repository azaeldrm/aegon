#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "aegon.h"

#define AEGON_LOG_TAG "AegonSDK"
#define AEGON_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, AEGON_LOG_TAG, __VA_ARGS__)

namespace {

JavaVM* g_jvm = nullptr;
jclass g_string_class = nullptr;
jmethodID g_string_bytes_charset_ctor = nullptr;
jobject g_utf8_charset = nullptr;
jclass g_exception_class = nullptr;
jmethodID g_exception_factory = nullptr;
jclass g_stats_class = nullptr;
jmethodID g_stats_ctor = nullptr;
jclass g_spec_stats_class = nullptr;
jmethodID g_spec_stats_ctor = nullptr;
jclass g_vision_stats_class = nullptr;
jmethodID g_vision_stats_ctor = nullptr;

std::mutex g_cancel_mutex;
std::unordered_map<jlong, std::shared_ptr<std::atomic<bool>>> g_active_cancels;

constexpr const char* kExceptionClassName = "dev/aegoninfer/aegon/AegonException";
constexpr const char* kExceptionFactorySig = "(ILjava/lang/String;)Ldev/aegoninfer/aegon/AegonException;";
constexpr const char* kStatsClassName = "dev/aegoninfer/aegon/NativeStats";
constexpr const char* kStatsCtorSig = "(IIDIDJ)V";
constexpr const char* kSpecStatsClassName = "dev/aegoninfer/aegon/NativeSpecStats";
constexpr const char* kSpecStatsCtorSig = "(JJJJJJJDDD)V";
constexpr const char* kVisionStatsClassName = "dev/aegoninfer/aegon/NativeVisionStats";
constexpr const char* kVisionStatsCtorSig = "(IIDDI)V";

const char* status_name(aegon_status_t status) {
    switch (status) {
        case AEGON_OK: return "AEGON_OK";
        case AEGON_ERR_INVALID_ARG: return "AEGON_ERR_INVALID_ARG";
        case AEGON_ERR_IO: return "AEGON_ERR_IO";
        case AEGON_ERR_FORMAT: return "AEGON_ERR_FORMAT";
        case AEGON_ERR_BACKEND: return "AEGON_ERR_BACKEND";
        case AEGON_ERR_OOM: return "AEGON_ERR_OOM";
        case AEGON_ERR_CONTEXT_FULL: return "AEGON_ERR_CONTEXT_FULL";
        case AEGON_ERR_CANCELLED: return "AEGON_ERR_CANCELLED";
        default: return "AEGON_ERR_UNKNOWN";
    }
}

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
    jmethodID exc_factory = g_exception_factory;
    jclass local_cls = nullptr;

    if (exc_cls == nullptr || exc_factory == nullptr) {
        local_cls = env->FindClass(kExceptionClassName);
        if (local_cls != nullptr) {
            exc_cls = local_cls;
            exc_factory = env->GetStaticMethodID(local_cls, "fromNativeCode", kExceptionFactorySig);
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

void throw_invalid_arg(JNIEnv* env, const char* message) {
    throw_aegon_exception(env, AEGON_ERR_INVALID_ARG, message);
}

template <typename T>
T* from_handle(jlong handle) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(handle));
}

template <typename T>
jlong to_handle(T* ptr) {
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(ptr));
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

class ActiveCancelRegistration {
public:
    ActiveCancelRegistration(jlong session_ptr, std::shared_ptr<std::atomic<bool>> flag)
        : session_ptr_(session_ptr), flag_(std::move(flag)) {
        std::lock_guard<std::mutex> lock(g_cancel_mutex);
        g_active_cancels[session_ptr_] = flag_;
    }

    ~ActiveCancelRegistration() {
        std::lock_guard<std::mutex> lock(g_cancel_mutex);
        auto it = g_active_cancels.find(session_ptr_);
        if (it != g_active_cancels.end() && it->second == flag_) {
            g_active_cancels.erase(it);
        }
    }

    ActiveCancelRegistration(const ActiveCancelRegistration&) = delete;
    ActiveCancelRegistration& operator=(const ActiveCancelRegistration&) = delete;

private:
    jlong session_ptr_;
    std::shared_ptr<std::atomic<bool>> flag_;
};

struct TokenCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_token_bytes_method = nullptr;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
    bool cancelled = false;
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
    if (ctx == nullptr) {
        return 0;
    }

    if (ctx->cancel_flag && ctx->cancel_flag->load(std::memory_order_acquire)) {
        ctx->cancelled = true;
        return 1;
    }

    if (ctx->callback_global_ref == nullptr || ctx->on_token_bytes_method == nullptr) {
        return 0;
    }

    ScopedJniAttach guard(ctx->jvm);
    JNIEnv* env = guard.env();
    if (env == nullptr) {
        AEGON_LOGE("Failed to acquire JNIEnv in token callback");
        return 1;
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
        return 1;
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
            return 1;
        }
    }

    const jboolean should_stop = env->CallBooleanMethod(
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
        return 1;
    }

    if (should_stop) {
        ctx->cancelled = true;
        if (ctx->cancel_flag) {
            ctx->cancel_flag->store(true, std::memory_order_release);
        }
        return 1;
    }
    return 0;
}

}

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

static int aegon_pack_trampoline(
    float fraction,
    const char* stage,
    void* user_data
) {
    auto* ctx = static_cast<PackCallbackContext*>(user_data);
    if (ctx == nullptr || ctx->callback_global_ref == nullptr || ctx->on_progress_method == nullptr) {
        return 0;
    }
    if (ctx->cancelled || ctx->callback_threw) {
        return 1;
    }

    ScopedJniAttach guard(ctx->jvm);
    JNIEnv* env = guard.env();
    if (env == nullptr) {
        AEGON_LOGE("Failed to acquire JNIEnv in pack progress callback");
        return 1;
    }

    const char* stage_ptr = (stage != nullptr) ? stage : "";
    jstring stage_str = new_jstring_from_utf8(env, stage_ptr, std::strlen(stage_ptr));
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
        return 1;
    }

    const jboolean should_cancel = env->CallBooleanMethod(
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
        return 1;
    }

    if (should_cancel) {
        ctx->cancelled = true;
        return 1;
    }
    return 0;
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
    std::vector<aegon_image_t>& out_images
) {
    out_buffers.clear();
    out_images.clear();

    const jsize image_count = (images_rgb != nullptr) ? env->GetArrayLength(images_rgb) : 0;
    if (image_count < 0) {
        throw_invalid_arg(env, "Invalid images array length");
        return false;
    }
    if (image_count == 0) {
        return true;
    }

    if (widths == nullptr || heights == nullptr || strides == nullptr || max_tokens_per_image == nullptr) {
        throw_invalid_arg(env, "widths, heights, strides, and max_tokens_per_image must be non-null");
        return false;
    }
    if (env->GetArrayLength(widths) != image_count ||
        env->GetArrayLength(heights) != image_count ||
        env->GetArrayLength(strides) != image_count ||
        env->GetArrayLength(max_tokens_per_image) != image_count) {
        throw_invalid_arg(env, "Image metadata array lengths must match images_rgb length");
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
            throw_invalid_arg(env, "Image width and height must be positive");
            return false;
        }
        if (s < 0) {
            throw_invalid_arg(env, "Image stride must be >= 0");
            return false;
        }

        const uint64_t row_bytes = static_cast<uint64_t>(w) * 3u;
        const uint64_t eff_stride = (s == 0) ? row_bytes : static_cast<uint64_t>(s);
        if (eff_stride < row_bytes) {
            throw_invalid_arg(env, "Image stride must be 0 or >= width * 3");
            return false;
        }
        const uint64_t min_bytes = eff_stride * static_cast<uint64_t>(h - 1) + row_bytes;
        if (min_bytes > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
            throw_invalid_arg(env, "Image byte size exceeds JNI limit");
            return false;
        }

        jobject obj = env->GetObjectArrayElement(images_rgb, i);
        if (env->ExceptionCheck()) {
            return false;
        }
        if (obj == nullptr) {
            throw_invalid_arg(env, "Image pixel array element must be non-null");
            return false;
        }
        auto elem = static_cast<jbyteArray>(obj);
        const jsize byte_len = env->GetArrayLength(elem);
        if (byte_len < 0 || static_cast<uint64_t>(byte_len) < min_bytes) {
            env->DeleteLocalRef(elem);
            throw_invalid_arg(env, "Image pixel array is smaller than required by dimensions and stride");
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

        out_images[idx].rgb = out_buffers[idx].data();
        out_images[idx].width = static_cast<uint32_t>(w);
        out_images[idx].height = static_cast<uint32_t>(h);
        out_images[idx].stride = static_cast<uint32_t>(s);
        out_images[idx].max_tokens = mt_vec[idx] > 0 ? static_cast<uint32_t>(mt_vec[idx]) : 0u;
    }

    return true;
}

}

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
    g_jvm = vm;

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
        g_exception_factory = env->GetStaticMethodID(exc_cls, "fromNativeCode", kExceptionFactorySig);
        env->DeleteLocalRef(exc_cls);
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

    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void*) {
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
    }
    g_jvm = nullptr;
}

JNIEXPORT jstring JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetLastError(
    JNIEnv* env,
    jclass
) {
    const char* err = aegon_last_error();
    if (err == nullptr) {
        return new_jstring_from_utf8(env, "", 0);
    }
    return new_jstring_from_utf8(env, err, std::strlen(err));
}

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeTrimMemory(
    JNIEnv*,
    jclass,
    jint level
) {
    return static_cast<jlong>(aegon_trim_memory(static_cast<int32_t>(level)));
}

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeCreateEngine(
    JNIEnv* env,
    jclass,
    jint backend,
    jint num_threads,
    jstring dsp_lib_dir,
    jstring vk_cache_path,
    jint max_context_len,
    jint speculative_mode
) {
    if (backend < AEGON_BACKEND_AUTO || backend > AEGON_BACKEND_VULKAN) {
        throw_invalid_arg(env, "Invalid aegon_backend_t value");
        return 0;
    }
    if (speculative_mode < AEGON_SPECULATIVE_DEFAULT || speculative_mode > AEGON_SPECULATIVE_OFF) {
        throw_invalid_arg(env, "Invalid aegon_speculative_mode_t value");
        return 0;
    }

    std::string dsp_dir_str;
    const bool has_dsp_dir = copy_jstring_utf8(env, dsp_lib_dir, dsp_dir_str) && !dsp_dir_str.empty();
    std::string vk_cache_str;
    const bool has_vk_cache = copy_jstring_utf8(env, vk_cache_path, vk_cache_str) && !vk_cache_str.empty();

    aegon_engine_opts_t opts{};
    opts.backend = static_cast<aegon_backend_t>(backend);
    opts.num_threads = num_threads > 0 ? static_cast<uint32_t>(num_threads) : 0u;
    opts.dsp_lib_dir = has_dsp_dir ? dsp_dir_str.c_str() : nullptr;
    opts.vk_cache_path = has_vk_cache ? vk_cache_str.c_str() : nullptr;
    opts.max_context_len = max_context_len > 0 ? static_cast<uint32_t>(max_context_len) : 0u;
    opts.speculative_mode = static_cast<uint32_t>(speculative_mode);

    aegon_engine_t* engine = nullptr;
    const aegon_status_t status = aegon_engine_create(&opts, &engine);
    if (status != AEGON_OK || engine == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_BACKEND, "aegon_engine_create failed");
        return 0;
    }

    return to_handle(engine);
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeDestroyEngine(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr != 0) {
        aegon_engine_destroy(from_handle<aegon_engine_t>(engine_ptr));
    }
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeModelMaxContext(
    JNIEnv* env,
    jclass,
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

    uint32_t max_ctx = 0;
    const aegon_status_t status = aegon_model_max_context(
        from_handle<const aegon_engine_t>(engine_ptr),
        path_str.c_str(),
        &max_ctx
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_model_max_context failed");
        return 0;
    }

    const uint32_t max_jint = static_cast<uint32_t>(std::numeric_limits<jint>::max());
    return static_cast<jint>(std::min(max_ctx, max_jint));
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSetMoeTopK(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jint top_k
) {
    if (engine_ptr == 0) {
        throw_invalid_arg(env, "engine_ptr must be non-null");
        return;
    }
    if (top_k < 0) {
        throw_invalid_arg(env, "top_k must be >= 0");
        return;
    }

    const aegon_status_t status = aegon_engine_set_moe_top_k(
        from_handle<aegon_engine_t>(engine_ptr),
        static_cast<uint32_t>(top_k)
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_engine_set_moe_top_k failed");
    }
}

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeLoadModel(
    JNIEnv* env,
    jclass,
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

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeFreeModel(
    JNIEnv*,
    jclass,
    jlong model_ptr
) {
    if (model_ptr != 0) {
        aegon_model_free(from_handle<aegon_model_t>(model_ptr));
    }
}

JNIEXPORT jboolean JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeModelHasVision(
    JNIEnv*,
    jclass,
    jlong model_ptr
) {
    if (model_ptr == 0) {
        return JNI_FALSE;
    }
    return aegon_model_has_vision(from_handle<const aegon_model_t>(model_ptr)) != 0
        ? JNI_TRUE
        : JNI_FALSE;
}

JNIEXPORT jlong JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeCreateSession(
    JNIEnv* env,
    jclass,
    jlong model_ptr,
    jint max_context_len,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed,
    jint speculative_mode
) {
    if (model_ptr == 0) {
        throw_invalid_arg(env, "model_ptr must be non-null");
        return 0;
    }
    if (speculative_mode < AEGON_SPECULATIVE_DEFAULT || speculative_mode > AEGON_SPECULATIVE_OFF) {
        throw_invalid_arg(env, "Invalid aegon_speculative_mode_t value");
        return 0;
    }

    aegon_session_opts_t opts{};
    opts.max_context_len = max_context_len > 0 ? static_cast<uint32_t>(max_context_len) : 0u;
    opts.temperature = temperature;
    opts.top_p = top_p;
    opts.top_k = top_k > 0 ? static_cast<uint32_t>(top_k) : 0u;
    opts.seed = static_cast<uint64_t>(seed);
    opts.speculative_mode = static_cast<uint32_t>(speculative_mode);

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

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeResetSession(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr != 0) {
        aegon_session_reset(from_handle<aegon_session_t>(session_ptr));
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeDestroySession(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr != 0) {
        aegon_session_destroy(from_handle<aegon_session_t>(session_ptr));
    }
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSessionMaxContext(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        return 0;
    }
    const uint32_t ctx = aegon_session_max_context(from_handle<const aegon_session_t>(session_ptr));
    const uint32_t max_jint = static_cast<uint32_t>(std::numeric_limits<jint>::max());
    return static_cast<jint>(std::min(ctx, max_jint));
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSetSampling(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return;
    }
    if (top_k < 0) {
        throw_invalid_arg(env, "top_k must be >= 0");
        return;
    }

    const aegon_status_t status = aegon_session_set_sampling(
        from_handle<aegon_session_t>(session_ptr),
        temperature,
        top_p,
        static_cast<uint32_t>(top_k),
        static_cast<uint64_t>(seed)
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_sampling failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSetDraftModel(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jstring draft_dir
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return;
    }

    std::string dir_str;
    const char* dir_cstr = nullptr;
    if (draft_dir != nullptr) {
        if (!copy_jstring_utf8(env, draft_dir, dir_str)) {
            if (!env->ExceptionCheck()) {
                throw_invalid_arg(env, "Failed to read draft_dir string");
            }
            return;
        }
        if (!dir_str.empty()) {
            dir_cstr = dir_str.c_str();
        }
    }

    const aegon_status_t status = aegon_session_set_draft_model(
        from_handle<aegon_session_t>(session_ptr),
        dir_cstr
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_draft_model failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeSetLoops(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jint loops,
    jboolean share_attention_cache
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return;
    }
    if (loops < 0) {
        throw_invalid_arg(env, "loops must be >= 1");
        return;
    }

    const aegon_status_t status = aegon_session_set_loops(
        from_handle<aegon_session_t>(session_ptr),
        static_cast<uint32_t>(loops),
        share_attention_cache ? 1 : 0
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_loops failed");
    }
}

JNIEXPORT jintArray JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetLoops(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return nullptr;
    }

    uint32_t loops = 1;
    uint32_t max_loops = 1;
    const aegon_status_t status = aegon_session_get_loops(
        from_handle<const aegon_session_t>(session_ptr),
        &loops,
        &max_loops
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_loops failed");
        return nullptr;
    }

    const uint32_t max_jint = static_cast<uint32_t>(std::numeric_limits<jint>::max());
    const jint pair[2] = {
        static_cast<jint>(std::min(loops, max_jint)),
        static_cast<jint>(std::min(max_loops, max_jint)),
    };
    jintArray result = env->NewIntArray(2);
    if (result == nullptr) {
        return nullptr;
    }
    env->SetIntArrayRegion(result, 0, 2, pair);
    return result;
}

JNIEXPORT jintArray JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeTokenize(
    JNIEnv* env,
    jclass,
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

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativePrefill(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jintArray tokens_arr
) {
    if (session_ptr == 0 || tokens_arr == nullptr) {
        throw_invalid_arg(env, "session_ptr and tokens must be non-null");
        return;
    }
    const jsize len = env->GetArrayLength(tokens_arr);
    if (len < 0) {
        throw_invalid_arg(env, "Invalid tokens array length");
        return;
    }
    std::vector<int32_t> tokens(static_cast<size_t>(len));
    if (len > 0) {
        env->GetIntArrayRegion(tokens_arr, 0, len, reinterpret_cast<jint*>(tokens.data()));
        if (env->ExceptionCheck()) {
            return;
        }
    }
    const aegon_status_t status = aegon_prefill(
        from_handle<aegon_session_t>(session_ptr),
        tokens.empty() ? nullptr : tokens.data(),
        tokens.size()
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_prefill failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativePrefillMultimodal(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image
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

    std::vector<std::vector<uint8_t>> image_buffers;
    std::vector<aegon_image_t> c_images;
    if (!extract_c_images(env, images_rgb, widths, heights, strides, max_tokens_per_image, image_buffers, c_images)) {
        return;
    }

    const char* prompt_ptr = prompt_bytes.empty() ? "" : prompt_bytes.data();
    const aegon_status_t status = aegon_session_prefill_multimodal(
        from_handle<aegon_session_t>(session_ptr),
        prompt_ptr,
        prompt_bytes.size(),
        c_images.empty() ? nullptr : c_images.data(),
        c_images.size()
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_prefill_multimodal failed");
    }
}

JNIEXPORT jint JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeDecodeStep(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return -1;
    }
    int32_t next_token = -1;
    const aegon_status_t status = aegon_decode_step(
        from_handle<aegon_session_t>(session_ptr),
        &next_token
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_decode_step failed");
        return -1;
    }
    return static_cast<jint>(next_token);
}

JNIEXPORT jboolean JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGenerate(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jint max_new_tokens,
    jobject callback
) {
    if (session_ptr == 0 || prompt_utf8 == nullptr) {
        throw_invalid_arg(env, "session_ptr and prompt_utf8 must be non-null");
        return JNI_FALSE;
    }

    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_utf8, prompt_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_arg(env, "Failed to read prompt_utf8 byte array");
        }
        return JNI_FALSE;
    }

    TokenCallbackContext cb_ctx{};
    JavaVM* vm = g_jvm;
    if (vm == nullptr) {
        env->GetJavaVM(&vm);
    }
    cb_ctx.jvm = vm;
    cb_ctx.cancel_flag = std::make_shared<std::atomic<bool>>(false);

    ActiveCancelRegistration cancel_guard(session_ptr, cb_ctx.cancel_flag);

    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls == nullptr) {
            throw_invalid_arg(env, "Failed to inspect RawTokenCallback class");
            return JNI_FALSE;
        }
        jmethodID method_id = env->GetMethodID(cb_cls, "onTokenBytes", "(I[B)Z");
        env->DeleteLocalRef(cb_cls);
        if (method_id == nullptr) {
            return JNI_FALSE;
        }

        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        if (cb_ctx.callback_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OOM, "Failed to create GlobalRef for RawTokenCallback");
            return JNI_FALSE;
        }
        cb_ctx.on_token_bytes_method = method_id;
    }

    const uint32_t max_tokens = max_new_tokens > 0 ? static_cast<uint32_t>(max_new_tokens) : 0u;
    const char* prompt_ptr = prompt_bytes.empty() ? "" : prompt_bytes.data();

    const aegon_status_t status = aegon_generate(
        from_handle<aegon_session_t>(session_ptr),
        prompt_ptr,
        prompt_bytes.size(),
        max_tokens,
        aegon_token_trampoline,
        &cb_ctx
    );

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return JNI_FALSE;
    }

    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_generate failed");
        return JNI_FALSE;
    }

    const bool was_cancelled = cb_ctx.cancelled ||
        (cb_ctx.cancel_flag && cb_ctx.cancel_flag->load(std::memory_order_acquire));
    return was_cancelled ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGenerateMultimodal(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray strides,
    jintArray max_tokens_per_image,
    jint max_new_tokens,
    jobject callback
) {
    if (session_ptr == 0 || prompt_utf8 == nullptr) {
        throw_invalid_arg(env, "session_ptr and prompt_utf8 must be non-null");
        return JNI_FALSE;
    }

    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_utf8, prompt_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_arg(env, "Failed to read prompt_utf8 byte array");
        }
        return JNI_FALSE;
    }

    std::vector<std::vector<uint8_t>> image_buffers;
    std::vector<aegon_image_t> c_images;
    if (!extract_c_images(env, images_rgb, widths, heights, strides, max_tokens_per_image, image_buffers, c_images)) {
        return JNI_FALSE;
    }

    TokenCallbackContext cb_ctx{};
    JavaVM* vm = g_jvm;
    if (vm == nullptr) {
        env->GetJavaVM(&vm);
    }
    cb_ctx.jvm = vm;
    cb_ctx.cancel_flag = std::make_shared<std::atomic<bool>>(false);

    ActiveCancelRegistration cancel_guard(session_ptr, cb_ctx.cancel_flag);

    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls == nullptr) {
            throw_invalid_arg(env, "Failed to inspect RawTokenCallback class");
            return JNI_FALSE;
        }
        jmethodID method_id = env->GetMethodID(cb_cls, "onTokenBytes", "(I[B)Z");
        env->DeleteLocalRef(cb_cls);
        if (method_id == nullptr) {
            return JNI_FALSE;
        }

        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        if (cb_ctx.callback_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OOM, "Failed to create GlobalRef for RawTokenCallback");
            return JNI_FALSE;
        }
        cb_ctx.on_token_bytes_method = method_id;
    }

    const uint32_t max_tokens = max_new_tokens > 0 ? static_cast<uint32_t>(max_new_tokens) : 0u;
    const char* prompt_ptr = prompt_bytes.empty() ? "" : prompt_bytes.data();

    const aegon_status_t status = aegon_generate_multimodal(
        from_handle<aegon_session_t>(session_ptr),
        prompt_ptr,
        prompt_bytes.size(),
        c_images.empty() ? nullptr : c_images.data(),
        c_images.size(),
        max_tokens,
        aegon_token_trampoline,
        &cb_ctx
    );

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return JNI_FALSE;
    }

    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_generate_multimodal failed");
        return JNI_FALSE;
    }

    const bool was_cancelled = cb_ctx.cancelled ||
        (cb_ctx.cancel_flag && cb_ctx.cancel_flag->load(std::memory_order_acquire));
    return was_cancelled ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeCancelGeneration(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cancel_mutex);
    auto it = g_active_cancels.find(session_ptr);
    if (it != g_active_cancels.end() && it->second) {
        it->second->store(true, std::memory_order_release);
    }
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetStats(
    JNIEnv* env,
    jclass,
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
        stats_ctor = env->GetMethodID(local_cls, "<init>", kStatsCtorSig);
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

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetSpecStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return nullptr;
    }

    aegon_spec_stats_t stats{};
    const aegon_status_t status = aegon_session_get_spec_stats(
        from_handle<const aegon_session_t>(session_ptr),
        &stats
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_spec_stats failed");
        return nullptr;
    }

    jclass spec_cls = g_spec_stats_class;
    jmethodID spec_ctor = g_spec_stats_ctor;
    jclass local_cls = nullptr;

    if (spec_cls == nullptr || spec_ctor == nullptr) {
        local_cls = env->FindClass(kSpecStatsClassName);
        if (local_cls == nullptr) {
            return nullptr;
        }
        spec_cls = local_cls;
        spec_ctor = env->GetMethodID(local_cls, "<init>", kSpecStatsCtorSig);
        if (spec_ctor == nullptr) {
            env->DeleteLocalRef(local_cls);
            return nullptr;
        }
    }

    jobject result = env->NewObject(
        spec_cls,
        spec_ctor,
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

    return result;
}

JNIEXPORT jobject JNICALL Java_dev_aegoninfer_aegon_AegonNative_nativeGetVisionStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_arg(env, "session_ptr must be non-null");
        return nullptr;
    }

    aegon_vision_stats_t stats{};
    const aegon_status_t status = aegon_session_get_vision_stats(
        from_handle<const aegon_session_t>(session_ptr),
        &stats
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_vision_stats failed");
        return nullptr;
    }

    jclass vstats_cls = g_vision_stats_class;
    jmethodID vstats_ctor = g_vision_stats_ctor;
    jclass local_cls = nullptr;

    if (vstats_cls == nullptr || vstats_ctor == nullptr) {
        local_cls = env->FindClass(kVisionStatsClassName);
        if (local_cls == nullptr) {
            return nullptr;
        }
        vstats_cls = local_cls;
        vstats_ctor = env->GetMethodID(local_cls, "<init>", kVisionStatsCtorSig);
        if (vstats_ctor == nullptr) {
            env->DeleteLocalRef(local_cls);
            return nullptr;
        }
    }

    jobject result = env->NewObject(
        vstats_cls,
        vstats_ctor,
        static_cast<jint>(stats.images),
        static_cast<jint>(stats.image_tokens),
        static_cast<jdouble>(stats.encode_ms),
        static_cast<jdouble>(stats.load_ms),
        static_cast<jint>(stats.encoder_backend)
    );

    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }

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
        throw_invalid_arg(env, "input_path and output_path must be non-null");
        return;
    }
    if (profile < AEGON_PACK_Q4 || profile > AEGON_PACK_Q3_S) {
        throw_invalid_arg(env, "Invalid aegon_pack_profile_t value");
        return;
    }

    std::string in_str;
    std::string out_str;
    if (!copy_jstring_utf8(env, input_path, in_str) || in_str.empty()) {
        throw_invalid_arg(env, "input_path must be a non-empty string");
        return;
    }
    if (!copy_jstring_utf8(env, output_path, out_str) || out_str.empty()) {
        throw_invalid_arg(env, "output_path must be a non-empty string");
        return;
    }

    PackCallbackContext cb_ctx{};
    JavaVM* vm = g_jvm;
    if (vm == nullptr) {
        env->GetJavaVM(&vm);
    }
    cb_ctx.jvm = vm;

    aegon_pack_progress_cb cb_fn = nullptr;
    void* cb_user_data = nullptr;

    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls == nullptr) {
            throw_invalid_arg(env, "Failed to inspect AegonPackProgressCallback class");
            return;
        }
        jmethodID method_id = env->GetMethodID(cb_cls, "onProgress", "(FLjava/lang/String;)Z");
        env->DeleteLocalRef(cb_cls);
        if (method_id == nullptr) {
            return;
        }

        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        if (cb_ctx.callback_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OOM, "Failed to create GlobalRef for AegonPackProgressCallback");
            return;
        }
        cb_ctx.on_progress_method = method_id;
        cb_fn = aegon_pack_trampoline;
        cb_user_data = &cb_ctx;
    }

    const aegon_status_t status = aegon_pack_file(
        in_str.c_str(),
        out_str.c_str(),
        static_cast<aegon_pack_profile_t>(profile),
        cb_fn,
        cb_user_data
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
        throw_invalid_arg(env, "input_path and output_path must be non-null");
        return;
    }
    if (profile < AEGON_PACK_Q4 || profile > AEGON_PACK_Q3_S) {
        throw_invalid_arg(env, "Invalid aegon_pack_profile_t value");
        return;
    }

    std::string in_str;
    std::string out_str;
    if (!copy_jstring_utf8(env, input_path, in_str) || in_str.empty()) {
        throw_invalid_arg(env, "input_path must be a non-empty string");
        return;
    }
    if (!copy_jstring_utf8(env, output_path, out_str) || out_str.empty()) {
        throw_invalid_arg(env, "output_path must be a non-empty string");
        return;
    }

    std::string vision_str;
    const bool has_vision = (vision_path != nullptr) &&
        copy_jstring_utf8(env, vision_path, vision_str) &&
        !vision_str.empty();

    PackCallbackContext cb_ctx{};
    JavaVM* vm = g_jvm;
    if (vm == nullptr) {
        env->GetJavaVM(&vm);
    }
    cb_ctx.jvm = vm;

    aegon_pack_progress_cb cb_fn = nullptr;
    void* cb_user_data = nullptr;

    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls == nullptr) {
            throw_invalid_arg(env, "Failed to inspect AegonPackProgressCallback class");
            return;
        }
        jmethodID method_id = env->GetMethodID(cb_cls, "onProgress", "(FLjava/lang/String;)Z");
        env->DeleteLocalRef(cb_cls);
        if (method_id == nullptr) {
            return;
        }

        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        if (cb_ctx.callback_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OOM, "Failed to create GlobalRef for AegonPackProgressCallback");
            return;
        }
        cb_ctx.on_progress_method = method_id;
        cb_fn = aegon_pack_trampoline;
        cb_user_data = &cb_ctx;
    }

    const aegon_status_t status = aegon_pack_file_with_vision(
        in_str.c_str(),
        has_vision ? vision_str.c_str() : nullptr,
        out_str.c_str(),
        static_cast<aegon_pack_profile_t>(profile),
        cb_fn,
        cb_user_data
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
