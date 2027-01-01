#include <jni.h>
#include <android/log.h>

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
#include <vector>

#include "aegon.h"

#define AEGON_LOG_TAG "AegonJNI"
#define AEGON_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, AEGON_LOG_TAG, __VA_ARGS__)

namespace {

JavaVM* g_jvm = nullptr;
jclass g_string_class = nullptr;
jmethodID g_string_bytes_charset_ctor = nullptr;
jobject g_utf8_charset = nullptr;
jclass g_exception_class = nullptr;
jmethodID g_exception_ctor = nullptr;
jclass g_stats_class = nullptr;
jmethodID g_stats_ctor = nullptr;
jclass g_spec_stats_class = nullptr;
jmethodID g_spec_stats_ctor = nullptr;
jclass g_vision_stats_class = nullptr;
jmethodID g_vision_stats_ctor = nullptr;
jclass g_model_info_class = nullptr;
jmethodID g_model_info_ctor = nullptr;

std::mutex g_cancel_mutex;
std::unordered_map<jlong, std::shared_ptr<std::atomic<bool>>> g_active_cancels;

constexpr const char* kExceptionClassName = "dev/aegon/chat/engine/AegonNativeException";
constexpr const char* kStatsClassName = "dev/aegon/chat/engine/NativeStats";
constexpr const char* kSpecStatsClassName = "dev/aegon/chat/engine/NativeSpecStats";
constexpr const char* kVisionStatsClassName = "dev/aegon/chat/engine/NativeVisionStats";
constexpr const char* kModelInfoClassName = "dev/aegon/chat/engine/NativeModelInfo";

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

jstring new_jstring_from_cstr(JNIEnv* env, const char* str) {
    if (str == nullptr) {
        return new_jstring_from_utf8(env, "", 0);
    }
    return new_jstring_from_utf8(env, str, std::strlen(str));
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

inline bool is_utf8_cont(uint8_t b) {
    return (b & 0xC0u) == 0x80u;
}

size_t utf8_complete_prefix_len(const char* data, size_t len) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = bytes[i];
        if (b0 < 0x80u) {
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 2 > len) {
                return i;
            }
            if (is_utf8_cont(bytes[i + 1])) {
                i += 2;
            } else {
                i += 1;
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            auto valid_b1 = [&](uint8_t b1) -> bool {
                if (b0 == 0xE0u) return b1 >= 0xA0u && b1 <= 0xBFu;
                if (b0 == 0xEDu) return b1 >= 0x80u && b1 <= 0x9Fu;
                return is_utf8_cont(b1);
            };
            if (i + 3 > len) {
                if (i + 1 == len || valid_b1(bytes[i + 1])) {
                    return i;
                }
                i += 1;
            } else if (valid_b1(bytes[i + 1]) && is_utf8_cont(bytes[i + 2])) {
                i += 3;
            } else {
                i += 1;
            }
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            auto valid_b1 = [&](uint8_t b1) -> bool {
                if (b0 == 0xF0u) return b1 >= 0x90u && b1 <= 0xBFu;
                if (b0 == 0xF4u) return b1 >= 0x80u && b1 <= 0x8Fu;
                return is_utf8_cont(b1);
            };
            if (i + 4 > len) {
                const bool ok1 = (i + 1 == len) || valid_b1(bytes[i + 1]);
                const bool ok2 = (i + 2 >= len) || is_utf8_cont(bytes[i + 2]);
                if (ok1 && ok2) {
                    return i;
                }
                i += 1;
            } else if (valid_b1(bytes[i + 1]) && is_utf8_cont(bytes[i + 2]) && is_utf8_cont(bytes[i + 3])) {
                i += 4;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    return i;
}

std::string build_error_message(aegon_status status, const char* fallback_context) {
    const char* err = aegon_last_error();
    if (err != nullptr && err[0] != '\0') {
        return std::string(err);
    }
    const char* name = aegon_status_name(status);
    std::string msg = (name != nullptr && name[0] != '\0') ? name : "UNKNOWN";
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
    jmethodID exc_ctor = g_exception_ctor;
    jclass local_cls = nullptr;

    if (exc_cls == nullptr || exc_ctor == nullptr) {
        local_cls = env->FindClass(kExceptionClassName);
        if (local_cls != nullptr) {
            exc_cls = local_cls;
            exc_ctor = env->GetMethodID(local_cls, "<init>", "(ILjava/lang/String;)V");
            if (exc_ctor == nullptr) {
                clear_pending_exception(env);
            }
        } else {
            clear_pending_exception(env);
        }
    }

    if (exc_cls != nullptr && exc_ctor != nullptr) {
        jstring jmsg = new_jstring_from_utf8(env, message);
        if (jmsg != nullptr) {
            jobject exc_obj = env->NewObject(exc_cls, exc_ctor, static_cast<jint>(status), jmsg);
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

bool build_c_images(
    JNIEnv* env,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray max_tokens_per_image,
    std::vector<std::vector<uint8_t>>& image_buffers,
    std::vector<aegon_image>& c_images
) {
    image_buffers.clear();
    c_images.clear();

    const jsize image_count = (images_rgb != nullptr) ? env->GetArrayLength(images_rgb) : 0;
    if (image_count < 0) {
        throw_invalid_use(env, "Invalid images array length");
        return false;
    }
    if (image_count == 0) {
        return true;
    }

    if (widths == nullptr || heights == nullptr || max_tokens_per_image == nullptr) {
        throw_invalid_use(env, "widths, heights, and max_tokens_per_image must be non-null");
        return false;
    }
    if (env->GetArrayLength(widths) != image_count ||
        env->GetArrayLength(heights) != image_count ||
        env->GetArrayLength(max_tokens_per_image) != image_count) {
        throw_invalid_use(env, "Image metadata array lengths must match images_rgb length");
        return false;
    }

    const auto count = static_cast<size_t>(image_count);
    std::vector<jint> w_vec(count);
    std::vector<jint> h_vec(count);
    std::vector<jint> mt_vec(count);

    env->GetIntArrayRegion(widths, 0, image_count, w_vec.data());
    if (env->ExceptionCheck()) return false;
    env->GetIntArrayRegion(heights, 0, image_count, h_vec.data());
    if (env->ExceptionCheck()) return false;
    env->GetIntArrayRegion(max_tokens_per_image, 0, image_count, mt_vec.data());
    if (env->ExceptionCheck()) return false;

    image_buffers.resize(count);
    c_images.resize(count);

    for (jsize i = 0; i < image_count; ++i) {
        const auto idx = static_cast<size_t>(i);
        const jint w = w_vec[idx];
        const jint h = h_vec[idx];
        if (w <= 0 || h <= 0) {
            throw_invalid_use(env, "Image width and height must be positive");
            return false;
        }
        const uint64_t expected_bytes =
            static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 3u;
        if (expected_bytes > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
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
        if (byte_len < 0 || static_cast<uint64_t>(byte_len) != expected_bytes) {
            env->DeleteLocalRef(elem);
            throw_invalid_use(env, "Image pixel array length does not match width * height * 3");
            return false;
        }

        image_buffers[idx].resize(static_cast<size_t>(expected_bytes));
        env->GetByteArrayRegion(
            elem,
            0,
            byte_len,
            reinterpret_cast<jbyte*>(image_buffers[idx].data())
        );
        env->DeleteLocalRef(elem);
        if (env->ExceptionCheck()) {
            return false;
        }

        c_images[idx].struct_size = sizeof(aegon_image);
        c_images[idx].rgb = image_buffers[idx].data();
        c_images[idx].width = static_cast<uint32_t>(w);
        c_images[idx].height = static_cast<uint32_t>(h);
        c_images[idx].stride = 0u;
        c_images[idx].max_tokens = mt_vec[idx] > 0 ? static_cast<uint32_t>(mt_vec[idx]) : 0u;
    }
    return true;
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
    ActiveCancelRegistration(jlong key_ptr, std::shared_ptr<std::atomic<bool>> flag)
        : key_ptr_(key_ptr), flag_(std::move(flag)) {
        if (key_ptr_ == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_cancel_mutex);
        g_active_cancels[key_ptr_] = flag_;
    }

    ~ActiveCancelRegistration() {
        if (key_ptr_ == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_cancel_mutex);
        auto it = g_active_cancels.find(key_ptr_);
        if (it != g_active_cancels.end() && it->second == flag_) {
            g_active_cancels.erase(it);
        }
    }

    ActiveCancelRegistration(const ActiveCancelRegistration&) = delete;
    ActiveCancelRegistration& operator=(const ActiveCancelRegistration&) = delete;

private:
    jlong key_ptr_;
    std::shared_ptr<std::atomic<bool>> flag_;
};

struct TokenCallbackContext {
    JavaVM* jvm = nullptr;
    jobject callback_global_ref = nullptr;
    jmethodID on_token_method = nullptr;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
    std::string utf8_pending;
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

bool emit_utf8_chunk(TokenCallbackContext* ctx, int32_t token_id, const char* data, size_t len) {
    if (ctx == nullptr || ctx->callback_global_ref == nullptr || ctx->on_token_method == nullptr) {
        return false;
    }

    ScopedJniAttach guard(ctx->jvm);
    JNIEnv* env = guard.env();
    if (env == nullptr) {
        AEGON_LOGE("Failed to acquire JNIEnv in token callback");
        return true;
    }

    jstring piece_str = new_jstring_from_utf8(env, data, len);
    if (piece_str == nullptr) {
        if (env->ExceptionCheck()) {
            jthrowable exc = env->ExceptionOccurred();
            env->ExceptionClear();
            if (exc != nullptr) {
                ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
                env->DeleteLocalRef(exc);
            }
            ctx->callback_threw = true;
        }
        return true;
    }

    const jboolean should_stop = env->CallBooleanMethod(
        ctx->callback_global_ref,
        ctx->on_token_method,
        static_cast<jint>(token_id),
        piece_str
    );

    env->DeleteLocalRef(piece_str);

    if (env->ExceptionCheck()) {
        jthrowable exc = env->ExceptionOccurred();
        env->ExceptionClear();
        if (exc != nullptr) {
            ctx->pending_exception = static_cast<jthrowable>(env->NewGlobalRef(exc));
            env->DeleteLocalRef(exc);
        }
        ctx->callback_threw = true;
        return true;
    }

    if (should_stop) {
        ctx->cancelled = true;
        if (ctx->cancel_flag) {
            ctx->cancel_flag->store(true, std::memory_order_release);
        }
        return true;
    }
    return false;
}

extern "C" {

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

    if (ctx->cancel_flag && ctx->cancel_flag->load(std::memory_order_acquire)) {
        ctx->cancelled = true;
        return 0;
    }

    if (ctx->callback_global_ref == nullptr || ctx->on_token_method == nullptr) {
        return 1;
    }

    if (piece_len > 0 && piece_utf8 != nullptr) {
        ctx->utf8_pending.append(piece_utf8, piece_len);
    }

    const size_t complete_len = utf8_complete_prefix_len(
        ctx->utf8_pending.data(),
        ctx->utf8_pending.size()
    );
    if (complete_len == 0) {
        return (ctx->cancel_flag && ctx->cancel_flag->load(std::memory_order_acquire)) ? 0 : 1;
    }

    const bool stop = emit_utf8_chunk(ctx, token_id, ctx->utf8_pending.data(), complete_len);
    ctx->utf8_pending.erase(0, complete_len);
    return stop ? 0 : 1;
}

}

struct PackCallbackContext {
    JavaVM* jvm = nullptr;
    jobject listener_global_ref = nullptr;
    jmethodID on_progress_method = nullptr;
    bool cancelled = false;
    bool callback_threw = false;
    jthrowable pending_exception = nullptr;

    ~PackCallbackContext() {
        if (jvm == nullptr) {
            return;
        }
        if (listener_global_ref == nullptr && pending_exception == nullptr) {
            return;
        }
        ScopedJniAttach guard(jvm);
        JNIEnv* env = guard.env();
        if (env == nullptr) {
            return;
        }
        if (listener_global_ref != nullptr) {
            env->DeleteGlobalRef(listener_global_ref);
            listener_global_ref = nullptr;
        }
        if (pending_exception != nullptr) {
            env->DeleteGlobalRef(pending_exception);
            pending_exception = nullptr;
        }
    }
};

extern "C" {

static int32_t aegon_pack_trampoline(
    float fraction,
    const char* stage,
    void* user_data
) {
    auto* ctx = static_cast<PackCallbackContext*>(user_data);
    if (ctx == nullptr || ctx->listener_global_ref == nullptr || ctx->on_progress_method == nullptr) {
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
        return 0;
    }

    const jboolean should_cancel = env->CallBooleanMethod(
        ctx->listener_global_ref,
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

    if (should_cancel) {
        ctx->cancelled = true;
        return 0;
    }
    return 1;
}

}

jboolean run_session_generate(
    JNIEnv* env,
    jlong engine_ptr,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    const std::vector<aegon_image>& c_images,
    jint max_new_tokens,
    jobject callback
) {
    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_utf8, prompt_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_use(env, "Failed to read prompt_utf8 byte array");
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

    ActiveCancelRegistration cancel_guard(engine_ptr, cb_ctx.cancel_flag);

    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls == nullptr) {
            throw_invalid_use(env, "Failed to inspect TokenCallback class");
            return JNI_FALSE;
        }
        jmethodID method_id = env->GetMethodID(cb_cls, "onToken", "(ILjava/lang/String;)Z");
        env->DeleteLocalRef(cb_cls);
        if (method_id == nullptr) {
            return JNI_FALSE;
        }

        cb_ctx.callback_global_ref = env->NewGlobalRef(callback);
        if (cb_ctx.callback_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OUT_OF_MEMORY, "Failed to create GlobalRef for TokenCallback");
            return JNI_FALSE;
        }
        cb_ctx.on_token_method = method_id;
    }

    const uint32_t max_tokens = max_new_tokens > 0 ? static_cast<uint32_t>(max_new_tokens) : 0u;
    const char* prompt_ptr = prompt_bytes.empty() ? "" : prompt_bytes.data();

    aegon_generate_params params{};
    aegon_generate_params_init(&params, sizeof(params));
    params.prompt = prompt_ptr;
    params.prompt_len = prompt_bytes.size();
    params.listener = (callback != nullptr) ? aegon_token_trampoline : nullptr;
    params.listener_user = &cb_ctx;
    params.max_new_tokens = max_tokens;
    params.images = c_images.empty() ? nullptr : c_images.data();
    params.image_count = c_images.size();

    aegon_result result{};
    result.struct_size = sizeof(result);

    const aegon_status status = aegon_session_generate(
        from_handle<aegon_session>(session_ptr),
        &params,
        &result
    );

    if (!cb_ctx.callback_threw &&
        !cb_ctx.cancelled &&
        status == AEGON_OK &&
        !(cb_ctx.cancel_flag && cb_ctx.cancel_flag->load(std::memory_order_acquire)) &&
        !cb_ctx.utf8_pending.empty() &&
        cb_ctx.callback_global_ref != nullptr) {
        emit_utf8_chunk(&cb_ctx, -1, cb_ctx.utf8_pending.data(), cb_ctx.utf8_pending.size());
        cb_ctx.utf8_pending.clear();
    }

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return JNI_FALSE;
    }

    if (status == AEGON_ERR_CANCELLED) {
        return JNI_TRUE;
    }

    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_generate failed");
        return JNI_FALSE;
    }

    const bool was_cancelled = cb_ctx.cancelled ||
        result.stopped != 0 ||
        (cb_ctx.cancel_flag && cb_ctx.cancel_flag->load(std::memory_order_acquire));
    return was_cancelled ? JNI_TRUE : JNI_FALSE;
}

jint run_pack(
    JNIEnv* env,
    jstring input_path,
    jstring vision_path,
    bool with_vision,
    jstring output_path,
    jint profile,
    jobject listener
) {
    if (input_path == nullptr || output_path == nullptr) {
        throw_invalid_use(env, "input_path and output_path must be non-null");
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    if (profile < AEGON_PACK_Q4 || profile > AEGON_PACK_Q3_S) {
        throw_invalid_use(env, "Invalid aegon_pack_profile value");
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }

    std::string in_str;
    std::string out_str;
    if (!copy_jstring_utf8(env, input_path, in_str) || in_str.empty()) {
        throw_invalid_use(env, "input_path must be a non-empty string");
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    if (!copy_jstring_utf8(env, output_path, out_str) || out_str.empty()) {
        throw_invalid_use(env, "output_path must be a non-empty string");
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }

    std::string vision_str;
    const bool has_vision = with_vision &&
        vision_path != nullptr &&
        copy_jstring_utf8(env, vision_path, vision_str) &&
        !vision_str.empty();

    PackCallbackContext cb_ctx{};
    JavaVM* vm = g_jvm;
    if (vm == nullptr) {
        env->GetJavaVM(&vm);
    }
    cb_ctx.jvm = vm;

    aegon_pack_progress_fn cb_fn = nullptr;
    void* cb_user_data = nullptr;

    if (listener != nullptr) {
        jclass listener_cls = env->GetObjectClass(listener);
        if (listener_cls == nullptr) {
            throw_invalid_use(env, "Failed to inspect PackProgressListener class");
            return static_cast<jint>(AEGON_ERR_INVALID_USE);
        }
        jmethodID method_id = env->GetMethodID(listener_cls, "onProgress", "(FLjava/lang/String;)Z");
        env->DeleteLocalRef(listener_cls);
        if (method_id == nullptr) {
            return static_cast<jint>(AEGON_ERR_INVALID_USE);
        }

        cb_ctx.listener_global_ref = env->NewGlobalRef(listener);
        if (cb_ctx.listener_global_ref == nullptr) {
            throw_aegon_exception(env, AEGON_ERR_OUT_OF_MEMORY, "Failed to create GlobalRef for PackProgressListener");
            return static_cast<jint>(AEGON_ERR_OUT_OF_MEMORY);
        }
        cb_ctx.on_progress_method = method_id;
        cb_fn = aegon_pack_trampoline;
        cb_user_data = &cb_ctx;
    }

    const aegon_status status = with_vision
        ? aegon_pack_file_with_vision(
            in_str.c_str(),
            has_vision ? vision_str.c_str() : nullptr,
            out_str.c_str(),
            static_cast<aegon_pack_profile>(profile),
            cb_fn,
            cb_user_data
        )
        : aegon_pack_file(
            in_str.c_str(),
            out_str.c_str(),
            static_cast<aegon_pack_profile>(profile),
            cb_fn,
            cb_user_data
        );

    if (cb_ctx.callback_threw && cb_ctx.pending_exception != nullptr) {
        env->Throw(cb_ctx.pending_exception);
        return static_cast<jint>(AEGON_ERR_CANCELLED);
    }

    if (status == AEGON_OK || status == AEGON_ERR_CANCELLED) {
        return static_cast<jint>(status);
    }

    throw_aegon_exception(
        env,
        status,
        with_vision ? "aegon_pack_file_with_vision failed" : "aegon_pack_file failed"
    );
    return static_cast<jint>(status);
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
        g_exception_ctor = env->GetMethodID(exc_cls, "<init>", "(ILjava/lang/String;)V");
        env->DeleteLocalRef(exc_cls);
    }
    clear_pending_exception(env);

    if (jclass stats_cls = env->FindClass(kStatsClassName)) {
        g_stats_class = static_cast<jclass>(env->NewGlobalRef(stats_cls));
        g_stats_ctor = env->GetMethodID(stats_cls, "<init>", "(IIDIDJ)V");
        env->DeleteLocalRef(stats_cls);
    }
    clear_pending_exception(env);

    if (jclass sstats_cls = env->FindClass(kSpecStatsClassName)) {
        g_spec_stats_class = static_cast<jclass>(env->NewGlobalRef(sstats_cls));
        g_spec_stats_ctor = env->GetMethodID(sstats_cls, "<init>", "(JJJJJJJDDD)V");
        env->DeleteLocalRef(sstats_cls);
    }
    clear_pending_exception(env);

    if (jclass vstats_cls = env->FindClass(kVisionStatsClassName)) {
        g_vision_stats_class = static_cast<jclass>(env->NewGlobalRef(vstats_cls));
        g_vision_stats_ctor = env->GetMethodID(vstats_cls, "<init>", "(IIDI)V");
        env->DeleteLocalRef(vstats_cls);
    }
    clear_pending_exception(env);

    if (jclass info_cls = env->FindClass(kModelInfoClassName)) {
        g_model_info_class = static_cast<jclass>(env->NewGlobalRef(info_cls));
        g_model_info_ctor = env->GetMethodID(
            info_cls,
            "<init>",
            "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;JIIIZZIJ)V"
        );
        env->DeleteLocalRef(info_cls);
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
            g_exception_ctor = nullptr;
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
        if (g_model_info_class != nullptr) {
            env->DeleteGlobalRef(g_model_info_class);
            g_model_info_class = nullptr;
            g_model_info_ctor = nullptr;
        }
    }
    g_jvm = nullptr;
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeAbiVersion(JNIEnv*, jclass) {
    return static_cast<jint>(aegon_abi_version());
}

JNIEXPORT jstring JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeStatusName(
    JNIEnv* env,
    jclass,
    jint status
) {
    return new_jstring_from_cstr(env, aegon_status_name(static_cast<aegon_status>(status)));
}

JNIEXPORT jstring JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetLastError(
    JNIEnv* env,
    jclass
) {
    return new_jstring_from_cstr(env, aegon_last_error());
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeVerifyModel(
    JNIEnv* env,
    jclass,
    jstring model_path
) {
    if (model_path == nullptr) {
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    std::string path_str;
    if (!copy_jstring_utf8(env, model_path, path_str) || path_str.empty()) {
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    return static_cast<jint>(aegon_verify_model(path_str.c_str()));
}

JNIEXPORT jlong JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeLoad(
    JNIEnv* env,
    jclass,
    jstring model_path,
    jint route,
    jint num_threads,
    jstring dsp_lib_dir,
    jstring vk_cache_path,
    jint max_context_len,
    jint speculative_mode
) {
    if (model_path == nullptr) {
        throw_invalid_use(env, "model_path must be non-null");
        return 0;
    }
    if (route < AEGON_ROUTE_AUTO || route > AEGON_ROUTE_CPU) {
        throw_invalid_use(env, "Invalid aegon_route value");
        return 0;
    }
    if (speculative_mode < AEGON_SPECULATIVE_DEFAULT || speculative_mode > AEGON_SPECULATIVE_OFF) {
        throw_invalid_use(env, "Invalid aegon_speculative_mode value");
        return 0;
    }

    std::string path_str;
    if (!copy_jstring_utf8(env, model_path, path_str) || path_str.empty()) {
        throw_invalid_use(env, "model_path must be a non-empty string");
        return 0;
    }
    std::string dsp_dir_str;
    const bool has_dsp_dir = copy_jstring_utf8(env, dsp_lib_dir, dsp_dir_str) && !dsp_dir_str.empty();
    std::string vk_cache_str;
    const bool has_vk_cache = copy_jstring_utf8(env, vk_cache_path, vk_cache_str) && !vk_cache_str.empty();

    aegon_options opts{};
    aegon_options_init(&opts, sizeof(opts));
    opts.model_path = path_str.c_str();
    opts.route = static_cast<aegon_route>(route);
    opts.threads = num_threads > 0 ? static_cast<int32_t>(num_threads) : 0;
    opts.dsp_lib_dir = has_dsp_dir ? dsp_dir_str.c_str() : nullptr;
    opts.vk_cache_path = has_vk_cache ? vk_cache_str.c_str() : nullptr;
    opts.max_context_len = max_context_len > 0 ? static_cast<uint32_t>(max_context_len) : 0u;
    opts.speculative_mode = static_cast<uint32_t>(speculative_mode);

    aegon_engine* engine = nullptr;
    const aegon_status status = aegon_load(&opts, &engine);
    if (status != AEGON_OK || engine == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_HARDWARE_FAILED, "aegon_load failed");
        return 0;
    }

    return to_handle(engine);
}

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeUnload(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr != 0) {
        aegon_unload(from_handle<aegon_engine>(engine_ptr));
    }
}

JNIEXPORT jobject JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetModelInfo(
    JNIEnv* env,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        throw_invalid_use(env, "engine_ptr must be non-null");
        return nullptr;
    }

    aegon_model_info info{};
    info.struct_size = sizeof(info);
    const aegon_status status = aegon_get_model_info(from_handle<const aegon_engine>(engine_ptr), &info);
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_get_model_info failed");
        return nullptr;
    }

    jclass info_cls = g_model_info_class;
    jmethodID info_ctor = g_model_info_ctor;
    jclass local_cls = nullptr;
    if (info_cls == nullptr || info_ctor == nullptr) {
        local_cls = env->FindClass(kModelInfoClassName);
        if (local_cls == nullptr) {
            return nullptr;
        }
        info_cls = local_cls;
        info_ctor = env->GetMethodID(
            local_cls,
            "<init>",
            "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;JIIIZZIJ)V"
        );
        if (info_ctor == nullptr) {
            env->DeleteLocalRef(local_cls);
            return nullptr;
        }
    }

    jstring jid = new_jstring_from_cstr(env, info.id);
    jstring jname = new_jstring_from_cstr(env, info.name);
    jstring jfamily = new_jstring_from_cstr(env, info.family);
    jstring jlicense = new_jstring_from_cstr(env, info.license);
    jobject result = nullptr;
    if (jid != nullptr && jname != nullptr && jfamily != nullptr && jlicense != nullptr) {
        result = env->NewObject(
            info_cls,
            info_ctor,
            jid,
            jname,
            jfamily,
            jlicense,
            static_cast<jlong>(info.memory_bytes),
            static_cast<jint>(info.route),
            static_cast<jint>(info.max_context_len),
            static_cast<jint>(info.vocab_size),
            info.has_vision != 0 ? JNI_TRUE : JNI_FALSE,
            info.is_moe != 0 ? JNI_TRUE : JNI_FALSE,
            static_cast<jint>(info.max_loops),
            static_cast<jlong>(info.vtcm_bytes)
        );
    }

    if (jid != nullptr) env->DeleteLocalRef(jid);
    if (jname != nullptr) env->DeleteLocalRef(jname);
    if (jfamily != nullptr) env->DeleteLocalRef(jfamily);
    if (jlicense != nullptr) env->DeleteLocalRef(jlicense);
    if (local_cls != nullptr) env->DeleteLocalRef(local_cls);
    return result;
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetRoute(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        return static_cast<jint>(AEGON_ROUTE_AUTO);
    }
    return static_cast<jint>(aegon_active_route(from_handle<const aegon_engine>(engine_ptr)));
}

JNIEXPORT jboolean JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeIsYielded(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        return JNI_FALSE;
    }
    return aegon_is_hardware_yielded(from_handle<const aegon_engine>(engine_ptr)) != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeYield(
    JNIEnv*,
    jclass,
    jlong engine_ptr,
    jint timeout_ms
) {
    if (engine_ptr == 0) {
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    return static_cast<jint>(aegon_yield(from_handle<aegon_engine>(engine_ptr), static_cast<int32_t>(timeout_ms)));
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeResume(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    return static_cast<jint>(aegon_resume(from_handle<aegon_engine>(engine_ptr)));
}

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeCancel(
    JNIEnv*,
    jclass,
    jlong engine_ptr,
    jlong job
) {
    if (engine_ptr == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_cancel_mutex);
        auto it = g_active_cancels.find(engine_ptr);
        if (it != g_active_cancels.end() && it->second) {
            it->second->store(true, std::memory_order_release);
        }
    }
    aegon_cancel(from_handle<aegon_engine>(engine_ptr), static_cast<int64_t>(job));
}

JNIEXPORT jboolean JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeModelHasVision(
    JNIEnv*,
    jclass,
    jlong engine_ptr
) {
    if (engine_ptr == 0) {
        return JNI_FALSE;
    }
    return aegon_model_has_vision(from_handle<const aegon_engine>(engine_ptr)) != 0
        ? JNI_TRUE
        : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeModelMaxContext(
    JNIEnv* env,
    jclass,
    jint route,
    jstring model_path
) {
    if (model_path == nullptr) {
        throw_invalid_use(env, "model_path must be non-null");
        return 0;
    }
    if (route < AEGON_ROUTE_AUTO || route > AEGON_ROUTE_CPU) {
        throw_invalid_use(env, "Invalid aegon_route value");
        return 0;
    }

    std::string path_str;
    if (!copy_jstring_utf8(env, model_path, path_str) || path_str.empty()) {
        throw_invalid_use(env, "model_path must be a non-empty string");
        return 0;
    }

    uint32_t max_ctx = 0;
    const aegon_status status = aegon_model_max_context(
        static_cast<aegon_route>(route),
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

JNIEXPORT jlong JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeCreateSession(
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
        throw_invalid_use(env, "engine_ptr must be non-null");
        return 0;
    }
    if (speculative_mode < AEGON_SPECULATIVE_DEFAULT || speculative_mode > AEGON_SPECULATIVE_OFF) {
        throw_invalid_use(env, "Invalid aegon_speculative_mode value");
        return 0;
    }

    aegon_session_opts opts{};
    aegon_session_opts_init(&opts, sizeof(opts));
    opts.max_context_len = max_context_len > 0 ? static_cast<uint32_t>(max_context_len) : 0u;
    opts.temperature = temperature;
    opts.top_p = top_p;
    opts.top_k = top_k > 0 ? static_cast<uint32_t>(top_k) : 0u;
    opts.seed = static_cast<uint64_t>(seed);
    opts.speculative_mode = static_cast<uint32_t>(speculative_mode);

    aegon_session* session = nullptr;
    const aegon_status status = aegon_session_create(
        from_handle<aegon_engine>(engine_ptr),
        &opts,
        &session
    );
    if (status != AEGON_OK || session == nullptr) {
        throw_aegon_exception(env, status != AEGON_OK ? status : AEGON_ERR_HARDWARE_FAILED, "aegon_session_create failed");
        return 0;
    }

    return to_handle(session);
}

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeSetSampling(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jfloat temperature,
    jfloat top_p,
    jint top_k,
    jlong seed
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return;
    }

    const aegon_status status = aegon_session_set_sampling(
        from_handle<aegon_session>(session_ptr),
        temperature,
        top_p,
        top_k > 0 ? static_cast<uint32_t>(top_k) : 0u,
        static_cast<uint64_t>(seed)
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_set_sampling failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeSetLoops(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jint loops,
    jboolean share_attention_cache
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return;
    }
    if (loops < 0) {
        throw_invalid_use(env, "loops must be >= 1");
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

JNIEXPORT jintArray JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetLoops(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return nullptr;
    }

    uint32_t loops = 1;
    uint32_t max_loops = 1;
    const aegon_status status = aegon_session_get_loops(
        from_handle<const aegon_session>(session_ptr),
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

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeResetSession(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr != 0) {
        aegon_session_reset(from_handle<aegon_session>(session_ptr));
    }
}

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeDestroySession(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr != 0) {
        aegon_session_destroy(from_handle<aegon_session>(session_ptr));
    }
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeSessionMaxContext(
    JNIEnv*,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        return 0;
    }
    const uint32_t ctx = aegon_session_max_context(from_handle<const aegon_session>(session_ptr));
    const uint32_t max_jint = static_cast<uint32_t>(std::numeric_limits<jint>::max());
    return static_cast<jint>(std::min(ctx, max_jint));
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeSetDraftModel(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jstring draft_dir
) {
    if (session_ptr == 0) {
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }
    if (draft_dir == nullptr) {
        const aegon_status status = aegon_session_set_draft_model(
            from_handle<aegon_session>(session_ptr),
            nullptr
        );
        return static_cast<jint>(status);
    }

    std::string dir_str;
    if (!copy_jstring_utf8(env, draft_dir, dir_str)) {
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        return static_cast<jint>(AEGON_ERR_INVALID_USE);
    }

    const aegon_status status = aegon_session_set_draft_model(
        from_handle<aegon_session>(session_ptr),
        dir_str.empty() ? nullptr : dir_str.c_str()
    );
    return static_cast<jint>(status);
}

JNIEXPORT jintArray JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeTokenize(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jbyteArray text_utf8,
    jboolean add_bos
) {
    if (engine_ptr == 0 || text_utf8 == nullptr) {
        throw_invalid_use(env, "engine_ptr and text_utf8 must be non-null");
        return nullptr;
    }

    std::vector<char> text_bytes;
    if (!copy_jbytearray(env, text_utf8, text_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_use(env, "Failed to read text_utf8 byte array");
        }
        return nullptr;
    }

    const auto* engine = from_handle<const aegon_engine>(engine_ptr);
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

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativePrefill(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jintArray tokens_arr
) {
    if (session_ptr == 0 || tokens_arr == nullptr) {
        throw_invalid_use(env, "session_ptr and tokens must be non-null");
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
        tokens.empty() ? nullptr : tokens.data(),
        tokens.size()
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_prefill failed");
    }
}

JNIEXPORT void JNICALL Java_dev_aegon_chat_engine_AegonNative_nativePrefillMultimodal(
    JNIEnv* env,
    jclass,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray max_tokens_per_image
) {
    if (session_ptr == 0 || prompt_utf8 == nullptr) {
        throw_invalid_use(env, "session_ptr and prompt_utf8 must be non-null");
        return;
    }

    std::vector<char> prompt_bytes;
    if (!copy_jbytearray(env, prompt_utf8, prompt_bytes)) {
        if (!env->ExceptionCheck()) {
            throw_invalid_use(env, "Failed to read prompt_utf8 byte array");
        }
        return;
    }

    std::vector<std::vector<uint8_t>> image_buffers;
    std::vector<aegon_image> c_images;
    if (!build_c_images(env, images_rgb, widths, heights, max_tokens_per_image, image_buffers, c_images)) {
        return;
    }

    const char* prompt_ptr = prompt_bytes.empty() ? "" : prompt_bytes.data();
    const aegon_status status = aegon_session_prefill_multimodal(
        from_handle<aegon_session>(session_ptr),
        prompt_ptr,
        prompt_bytes.size(),
        c_images.empty() ? nullptr : c_images.data(),
        c_images.size()
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_prefill_multimodal failed");
    }
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeDecodeStep(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return -1;
    }
    int32_t next_token = -1;
    const aegon_status status = aegon_session_decode_step(
        from_handle<aegon_session>(session_ptr),
        &next_token
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_decode_step failed");
        return -1;
    }
    return static_cast<jint>(next_token);
}

JNIEXPORT jboolean JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGenerate(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jint max_new_tokens,
    jobject callback
) {
    if (session_ptr == 0 || prompt_utf8 == nullptr) {
        throw_invalid_use(env, "session_ptr and prompt_utf8 must be non-null");
        return JNI_FALSE;
    }

    std::vector<aegon_image> c_images;
    return run_session_generate(env, engine_ptr, session_ptr, prompt_utf8, c_images, max_new_tokens, callback);
}

JNIEXPORT jboolean JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGenerateMultimodal(
    JNIEnv* env,
    jclass,
    jlong engine_ptr,
    jlong session_ptr,
    jbyteArray prompt_utf8,
    jobjectArray images_rgb,
    jintArray widths,
    jintArray heights,
    jintArray max_tokens_per_image,
    jint max_new_tokens,
    jobject callback
) {
    if (session_ptr == 0 || prompt_utf8 == nullptr) {
        throw_invalid_use(env, "session_ptr and prompt_utf8 must be non-null");
        return JNI_FALSE;
    }

    std::vector<std::vector<uint8_t>> image_buffers;
    std::vector<aegon_image> c_images;
    if (!build_c_images(env, images_rgb, widths, heights, max_tokens_per_image, image_buffers, c_images)) {
        return JNI_FALSE;
    }

    return run_session_generate(env, engine_ptr, session_ptr, prompt_utf8, c_images, max_new_tokens, callback);
}

JNIEXPORT jobject JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return nullptr;
    }

    aegon_stats stats{};
    stats.struct_size = sizeof(stats);
    const aegon_status status = aegon_session_get_stats(
        from_handle<const aegon_session>(session_ptr),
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

    return result;
}

JNIEXPORT jobject JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetSpecStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return nullptr;
    }

    aegon_spec_stats stats{};
    stats.struct_size = sizeof(stats);
    const aegon_status status = aegon_session_get_spec_stats(
        from_handle<const aegon_session>(session_ptr),
        &stats
    );
    if (status != AEGON_OK) {
        throw_aegon_exception(env, status, "aegon_session_get_spec_stats failed");
        return nullptr;
    }

    jclass sstats_cls = g_spec_stats_class;
    jmethodID sstats_ctor = g_spec_stats_ctor;
    jclass local_cls = nullptr;

    if (sstats_cls == nullptr || sstats_ctor == nullptr) {
        local_cls = env->FindClass(kSpecStatsClassName);
        if (local_cls == nullptr) {
            return nullptr;
        }
        sstats_cls = local_cls;
        sstats_ctor = env->GetMethodID(local_cls, "<init>", "(JJJJJJJDDD)V");
        if (sstats_ctor == nullptr) {
            env->DeleteLocalRef(local_cls);
            return nullptr;
        }
    }

    jobject result = env->NewObject(
        sstats_cls,
        sstats_ctor,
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

JNIEXPORT jobject JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeGetVisionStats(
    JNIEnv* env,
    jclass,
    jlong session_ptr
) {
    if (session_ptr == 0) {
        throw_invalid_use(env, "session_ptr must be non-null");
        return nullptr;
    }

    aegon_vision_stats stats{};
    stats.struct_size = sizeof(stats);
    const aegon_status status = aegon_session_get_vision_stats(
        from_handle<const aegon_session>(session_ptr),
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
        vstats_ctor = env->GetMethodID(local_cls, "<init>", "(IIDI)V");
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
        static_cast<jint>(stats.encoder_route)
    );

    if (local_cls != nullptr) {
        env->DeleteLocalRef(local_cls);
    }

    return result;
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativePackFile(
    JNIEnv* env,
    jclass,
    jstring input_path,
    jstring output_path,
    jint profile,
    jobject listener
) {
    return run_pack(env, input_path, nullptr, false, output_path, profile, listener);
}

JNIEXPORT jint JNICALL Java_dev_aegon_chat_engine_AegonNative_nativePackFileWithVision(
    JNIEnv* env,
    jclass,
    jstring input_path,
    jstring vision_path,
    jstring output_path,
    jint profile,
    jobject listener
) {
    return run_pack(env, input_path, vision_path, true, output_path, profile, listener);
}

JNIEXPORT jlong JNICALL Java_dev_aegon_chat_engine_AegonNative_nativeTrimMemory(
    JNIEnv*,
    jclass,
    jint level
) {
    return static_cast<jlong>(aegon_trim_memory(static_cast<int32_t>(level)));
}

}
