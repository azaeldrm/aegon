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
    applicationId = "dev.aegon.chat"
    minSdk = 31
    targetSdk = 36
    versionCode = (project.findProperty("aegonVersionCode") as? String)?.toIntOrNull() ?: 1
    versionName = (project.findProperty("aegonVersionName") as? String)?.takeIf { it.isNotBlank() } ?: "0.1.0"
    ndk { abiFilters += "arm64-v8a" }

    externalNativeBuild {
      cmake {
        cppFlags += listOf("-std=c++17", "-O2", "-Wall", "-Wextra")
        arguments += "-DANDROID_STL=c++_static"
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

  buildTypes {
    release {
      isMinifyEnabled = true
      isShrinkResources = true
      proguardFiles(
        getDefaultProguardFile("proguard-android-optimize.txt"),
        "proguard-rules.pro",
      )
      signingConfig = signingConfigs.getByName("debug")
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
  implementation("androidx.compose.material:material-icons-extended:1.7.8")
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
