package dev.aegoninfer.aegon

/** Hardware lease and pause state transition event type. */
public enum class HardwareEventType(
    /** Underlying native `aegon_hardware_event_type` integer value. */
    public val nativeValue: Int,
) {
    /** Hardware is free after `yieldHardware`, including late completion. */
    YIELDED(0),

    /** `resumeHardware` took effect. */
    RESUMED(1),

    /** NPU is busy and the engine started waiting. */
    WAITING(2),

    /** Job continued on another route. */
    FELL_BACK(3),

    /** Job returned to the NPU after an earlier fallback. */
    RETURNED(4),

    /** NPU failed and will not be used again until the model is reloaded. */
    NPU_DROPPED(5),
    ;

    public companion object {
        /** Returns the [HardwareEventType] for [value], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeValueOrNull(value: Int): HardwareEventType? =
            entries.firstOrNull { it.nativeValue == value }
    }
}

/** Reason associated with a [HardwareEvent] or route fallback. */
public enum class HardwareReason(
    /** Underlying native `aegon_hardware_reason` integer value. */
    public val nativeValue: Int,
) {
    /** Another process held the NPU. */
    NPU_BUSY(1),

    /** NPU initialization or execution failed. */
    NPU_FAILED(2),

    /** Device or model does not support the route. */
    NOT_SUPPORTED(3),

    /** Transition requested by the app. */
    APP_REQUEST(4),
    ;

    public companion object {
        /** Returns the [HardwareReason] for [value], or `null` for `0` or unknown values. */
        @JvmStatic
        public fun fromNativeValueOrNull(value: Int): HardwareReason? =
            if (value == 0) null else entries.firstOrNull { it.nativeValue == value }
    }
}

/** Hardware transition event delivered in order on an engine-owned thread. */
public class HardwareEvent(
    /** Event type describing the transition. */
    public val type: HardwareEventType,
    /** Route associated with the transition. */
    public val route: Route,
    /** Cause of the transition, or `null` when none applies. */
    public val reason: HardwareReason?,
    /** Wall-clock wait duration in milliseconds associated with the transition. */
    public val waitedMs: Double,
    /** Job identifier associated with the event, or `0` if none applies. */
    public val job: Long,
)

/** Listener notified of hardware state transitions on an engine-owned thread. */
public fun interface HardwareListener {
    /** Receives one ordered hardware state transition [event]. */
    public fun onHardwareEvent(event: HardwareEvent)
}
