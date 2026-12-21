import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.util.Properties

plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.android")
}

val sdkProps = Properties().apply {
  val propsFile = rootProject.file("../gradle.properties")
  if (propsFile.isFile) {
    propsFile.inputStream().use { load(it) }
  }
}

val aegonVersion: String =
  (project.findProperty("aegonVersion") as? String)?.trim()?.takeIf { it.isNotEmpty() }
    ?: sdkProps.getProperty("VERSION_NAME")?.trim()?.takeIf { it.isNotEmpty() }
    ?: "0.1.0"

android {
  namespace = "dev.aegoninfer.smoke"
  compileSdk = 36

  defaultConfig {
    applicationId = "dev.aegoninfer.smoke"
    minSdk = 29
    targetSdk = 36
    versionCode = 1
    versionName = "1.0"
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }

  packaging {
    jniLibs {
      useLegacyPackaging = true
    }
  }
}

kotlin {
  compilerOptions {
    jvmTarget.set(JvmTarget.JVM_17)
    allWarningsAsErrors.set(true)
  }
}

dependencies {
  implementation("dev.aegoninfer:aegon-android:$aegonVersion")
}
