package dev.aegon.chat.engine

enum class PackProfile(
    val nativeCode: Int,
    val tag: String,
    val displayLabel: String,
    val description: String,
) {
    Q3_M(
        nativeCode = AegonNative.PACK_PROFILE_Q3_M,
        tag = "q3_m",
        displayLabel = "q3_m",
        description = "Smaller (3-bit mixed)",
    ),
    Q4(
        nativeCode = AegonNative.PACK_PROFILE_Q4,
        tag = "q4",
        displayLabel = "q4",
        description = "Recommended",
    );

    companion object {
        val DEFAULT: PackProfile = Q4

        fun fromNativeCode(code: Int): PackProfile? =
            entries.firstOrNull { it.nativeCode == code }

        fun fromTag(tag: String?): PackProfile? =
            entries.firstOrNull { it.tag.equals(tag?.trim(), ignoreCase = true) }

        fun fromStored(value: String?): PackProfile {
            val trimmed = value?.trim() ?: return DEFAULT
            return entries.firstOrNull {
                it.name.equals(trimmed, ignoreCase = true) || it.tag.equals(trimmed, ignoreCase = true)
            } ?: DEFAULT
        }
    }
}
