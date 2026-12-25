import org.gradle.api.GradleException

plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.android")
  id("org.jetbrains.kotlin.plugin.compose")
}

android {
  namespace = "dev.aegon.chat"
  compileSdk = 36
  ndkVersion = "27.1.12297006"

  defaultConfig {
    applicationId = "dev.aegoninfer.bench"
    minSdk = 31
    targetSdk = 36
    versionCode = (project.findProperty("aegonVersionCode") as? String)?.toIntOrNull() ?: 1
    versionName = (project.findProperty("aegonVersionName") as? String)?.takeIf { it.isNotBlank() } ?: "0.1.1"
    ndk { abiFilters += "arm64-v8a" }

    externalNativeBuild {
      cmake {
        cppFlags += listOf("-std=c++17", "-O2", "-Wall", "-Wextra")
        arguments += listOf(
          "-DANDROID_STL=c++_static",
          "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
        )
      }
    }
  }

  externalNativeBuild {
    cmake {
      path = file("src/main/cpp/CMakeLists.txt")
      version = "3.22.1"
    }
  }

  sourceSets {
    getByName("main") {
      jniLibs.srcDirs("src/main/jniLibs")
      assets.srcDirs("src/main/assets")
    }
  }

  buildFeatures {
    compose = true
    buildConfig = true
  }

  val keystorePath = System.getenv("AEGON_KEYSTORE_PATH")?.trim().orEmpty()
  val hasReleaseKeystore = keystorePath.isNotEmpty()
  if (hasReleaseKeystore) {
    val keystoreFile = file(keystorePath)
    if (!keystoreFile.isFile) {
      throw GradleException(
        "AEGON_KEYSTORE_PATH points to a missing file: ${keystoreFile.absolutePath}",
      )
    }
    val missingVars = listOf(
      "AEGON_KEYSTORE_PASSWORD",
      "AEGON_KEY_ALIAS",
      "AEGON_KEY_PASSWORD",
    ).filter { System.getenv(it).isNullOrBlank() }
    if (missingVars.isNotEmpty()) {
      throw GradleException(
        "AEGON_KEYSTORE_PATH is set, but required signing environment variable(s) are missing or blank: " +
          missingVars.joinToString(", "),
      )
    }
    signingConfigs {
      create("release") {
        storeFile = keystoreFile
        storePassword = System.getenv("AEGON_KEYSTORE_PASSWORD")
        keyAlias = System.getenv("AEGON_KEY_ALIAS")
        keyPassword = System.getenv("AEGON_KEY_PASSWORD")
      }
    }
  }

  buildTypes {
    release {
      isMinifyEnabled = true
      isShrinkResources = true
      proguardFiles(
        getDefaultProguardFile("proguard-android-optimize.txt"),
        "proguard-rules.pro",
      )
      signingConfig = signingConfigs.getByName(if (hasReleaseKeystore) "release" else "debug")
    }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }

  testOptions {
    unitTests.isIncludeAndroidResources = true
  }

  packaging {
    jniLibs {
      useLegacyPackaging = true
    }
  }
}

kotlin {
  compilerOptions {
    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
  }
}

dependencies {
  implementation("androidx.core:core-ktx:1.17.0")
  implementation("androidx.activity:activity-compose:1.11.0")
  implementation("androidx.compose.ui:ui:1.10.5")
  implementation("androidx.compose.ui:ui-tooling-preview:1.10.5")
  implementation("androidx.compose.foundation:foundation:1.10.5")
  implementation("androidx.compose.material3:material3:1.4.0")
  debugImplementation("androidx.compose.ui:ui-tooling:1.10.5")
  implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.10.0")
  implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
  implementation("androidx.lifecycle:lifecycle-process:2.10.0")
  implementation("androidx.datastore:datastore-preferences:1.1.7")
  implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")

  testImplementation("junit:junit:4.13.2")
  testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.11.0")
  testImplementation("org.robolectric:robolectric:4.14.1")
  testImplementation("androidx.compose.ui:ui-test-junit4:1.10.5")
}
