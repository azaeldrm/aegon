import org.gradle.api.tasks.bundling.Zip
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
  id("com.android.library")
  id("org.jetbrains.kotlin.android")
  id("maven-publish")
}

val sdkVersion: String =
  (project.findProperty("aegonVersion") as? String)?.trim()?.takeIf { it.isNotEmpty() }
    ?: (project.findProperty("VERSION_NAME") as? String)?.trim()?.takeIf { it.isNotEmpty() }
    ?: "0.1.0"

group = "dev.aegoninfer"
version = sdkVersion

android {
  namespace = "dev.aegoninfer.aegon"
  compileSdk = 36
  ndkVersion = "27.1.12297006"

  defaultConfig {
    minSdk = 29
    consumerProguardFiles("consumer-rules.pro")

    ndk {
      abiFilters += "arm64-v8a"
    }

    externalNativeBuild {
      cmake {
        cppFlags += listOf("-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror")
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

  buildTypes {
    release {
      isMinifyEnabled = false
      proguardFiles(
        getDefaultProguardFile("proguard-android-optimize.txt"),
        "proguard-rules.pro",
      )
    }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }

  publishing {
    singleVariant("release") {
      withSourcesJar()
    }
  }
}

kotlin {
  explicitApi()
  compilerOptions {
    jvmTarget.set(JvmTarget.JVM_17)
    allWarningsAsErrors.set(true)
  }
}

tasks.withType<JavaCompile>().configureEach {
  options.compilerArgs.addAll(listOf("-Xlint:all", "-Werror"))
}

dependencies {
  testImplementation("junit:junit:4.13.2")
}

val localRepoDir = layout.buildDirectory.dir("local-maven")

publishing {
  publications {
    register<MavenPublication>("release") {
      groupId = "dev.aegoninfer"
      artifactId = "aegon-android"
      version = sdkVersion

      afterEvaluate {
        from(components["release"])
      }

      pom {
        name.set("Aegon Android SDK")
        description.set(
          "Zero-SDK on-device LLM inference engine for Android (Vulkan GPU, Hexagon v75 NPU, Hybrid, and CPU).",
        )
        url.set("https://aegoninfer.dev")
        licenses {
          license {
            name.set("MIT License")
            url.set("https://opensource.org/licenses/MIT")
          }
        }
        developers {
          developer {
            id.set("aegoninfer")
            name.set("Azael del Rosario")
            url.set("https://aegoninfer.dev")
          }
        }
        scm {
          url.set("https://github.com/aegoninfer/aegon")
        }
      }
    }
  }

  repositories {
    maven {
      name = "localStaging"
      url = uri(localRepoDir)
    }
  }
}

tasks.register<Delete>("cleanLocalMavenRepo") {
  delete(localRepoDir)
}

tasks.matching { it.name == "publishReleasePublicationToLocalStagingRepository" }.configureEach {
  dependsOn("cleanLocalMavenRepo")
}

tasks.register<Zip>("zipLocalMavenRepo") {
  dependsOn("publishReleasePublicationToLocalStagingRepository")
  from(localRepoDir)
  archiveBaseName.set("aegon-android")
  archiveVersion.set(sdkVersion)
  archiveClassifier.set("maven")
  destinationDirectory.set(layout.buildDirectory.dir("distributions"))
}
