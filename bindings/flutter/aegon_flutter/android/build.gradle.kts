val aegonVersionProp = (project.findProperty("aegonVersion")?.toString() ?: "").trim()
val aegonVersion: String =
  aegonVersionProp.ifEmpty {
    val pubspec = file("../pubspec.yaml")
    val match = Regex("""^version:\s*([0-9]+\.[0-9]+\.[0-9]+(?:[+-][^\s#]+)?)""", RegexOption.MULTILINE)
      .find(pubspec.readText(Charsets.UTF_8))
    match?.groupValues?.get(1)
      ?: throw GradleException("aegon_flutter: could not read version from ${pubspec.path}")
  }

val aegonMavenRepo: String? =
  (
    project.findProperty("aegonMavenRepo")?.toString()
      ?: System.getenv("AEGON_MAVEN_REPO")
    )
    ?.trim()
    ?.takeIf { it.isNotEmpty() }

group = "dev.aegoninfer.aegon.flutter"
version = aegonVersion

buildscript {
  val kotlinVersion = "2.4.20"
  repositories {
    google()
    mavenCentral()
  }

  dependencies {
    classpath("com.android.tools.build:gradle:9.3.1")
    classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:$kotlinVersion")
  }
}

allprojects {
  repositories {
    if (aegonMavenRepo != null) {
      maven { url = uri(aegonMavenRepo) }
    }
    google()
    mavenCentral()
  }
}

plugins {
  id("com.android.library")
}

android {
  namespace = "dev.aegoninfer.aegon.flutter"

  compileSdk = 36
  buildToolsVersion = "36.0.0"
  ndkVersion = "27.1.12297006"

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }

  sourceSets {
    getByName("main") {
      java.srcDirs("src/main/kotlin")
    }
  }

  defaultConfig {
    minSdk = 31
    ndk {
      abiFilters += listOf("arm64-v8a", "x86_64")
    }
  }
}

kotlin {
  compilerOptions {
    jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
  }
}

dependencies {
  implementation("dev.aegoninfer:aegon-android:$aegonVersion")
}

tasks.register<JavaExec>("runKotlinUnitTests") {
  group = "verification"
  description = "Runs pure-JVM Kotlin unit tests for AegonFlutterPlugin."
  val mainCompile = tasks.named<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>("compileDebugKotlin")
  val testCompile = tasks.named<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>("compileDebugUnitTestKotlin")
  dependsOn(mainCompile, testCompile)
  mainClass.set("dev.aegoninfer.aegon.flutter.AegonFlutterPluginTestKt")
  classpath = files(
    mainCompile.flatMap { it.destinationDirectory },
    testCompile.flatMap { it.destinationDirectory },
    testCompile.map { it.libraries },
  )
}
