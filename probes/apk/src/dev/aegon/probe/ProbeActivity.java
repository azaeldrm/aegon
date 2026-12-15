package dev.aegon.probe;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

public class ProbeActivity extends Activity {
    private static final String TAG = "AEGON_PROBE";

    static {
        System.loadLibrary("aegon_probe");
    }

    private static native String nativeRunProbe(String dspDir);

    private String extractDspLib() throws Exception {
        File dspDir = new File(getFilesDir(), "dsp");
        if (!dspDir.exists() && !dspDir.mkdirs()) {
            throw new RuntimeException("Failed to create " + dspDir);
        }
        File dst = new File(dspDir, "libaegon_probe_skel.so");
        try (InputStream in = getAssets().open("dsp/libaegon_probe_skel.so");
             FileOutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
        }
        return dspDir.getAbsolutePath();
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        TextView tv = new TextView(this);
        tv.setText("Running Aegon Milestone 0 probe...");
        ScrollView sv = new ScrollView(this);
        sv.addView(tv);
        setContentView(sv);

        new Thread(() -> {
            String report;
            try {
                String dspDir = extractDspLib();
                report = nativeRunProbe(dspDir);
            } catch (Throwable t) {
                report = "JAVA EXCEPTION: " + Log.getStackTraceString(t);
            }

            // Write full report to app external files dir (readable via adb shell)
            try {
                File extDir = getExternalFilesDir(null);
                if (extDir != null) {
                    File f = new File(extDir, "probe_report.txt");
                    try (FileOutputStream fos = new FileOutputStream(f)) {
                        fos.write(report.getBytes(StandardCharsets.UTF_8));
                    }
                    Log.i(TAG, "REPORT_SAVED=" + f.getAbsolutePath());
                }
            } catch (Throwable t) {
                Log.e(TAG, "Failed to save report", t);
            }

            for (String line : report.split("\n")) {
                Log.i(TAG, line);
            }
            Log.i(TAG, "=== AEGON_PROBE_DONE ===");

            final String finalReport = report;
            runOnUiThread(() -> tv.setText(finalReport));
        }).start();
    }
}
