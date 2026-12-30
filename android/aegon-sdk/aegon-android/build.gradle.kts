import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.provider.ListProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.AbstractCopyTask
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.Optional
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.OutputFile
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.api.tasks.bundling.Zip
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.KotlinVersion
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.Locale

plugins {
  id("com.android.library")
  id("org.jetbrains.kotlin.android")
  id("maven-publish")
}

abstract class StageAegonAttributionTask : DefaultTask() {
  @get:InputFile
  abstract val licenseFile: RegularFileProperty

  @get:Optional
  @get:InputFile
  abstract val noticeFile: RegularFileProperty

  @get:OutputDirectory
  abstract val outputDir: DirectoryProperty

  @TaskAction
  fun stage() {
    val outRoot = outputDir.get().asFile
    if (outRoot.exists()) {
      outRoot.deleteRecursively()
    }
    val metaDir = File(outRoot, "META-INF/dev.aegoninfer.aegon")
    metaDir.mkdirs()
    val lic = licenseFile.get().asFile
    if (!lic.isFile) {
      throw GradleException("aegon: missing LICENSE file at ${lic.absolutePath}")
    }
    Files.copy(lic.toPath(), File(metaDir, lic.name).toPath(), StandardCopyOption.REPLACE_EXISTING)
    val notice = noticeFile.orNull?.asFile
    if (notice != null && notice.isFile) {
      Files.copy(notice.toPath(), File(metaDir, notice.name).toPath(), StandardCopyOption.REPLACE_EXISTING)
    }
  }
}

abstract class VerifyDspAssetTask : DefaultTask() {
  @get:Input
  abstract val dspDirPath: Property<String>

  @get:Input
  abstract val skeletonFilenames: ListProperty<String>

  @get:InputFiles
  @get:PathSensitive(PathSensitivity.RELATIVE)
  abstract val sourceFiles: ConfigurableFileCollection

  @get:OutputFile
  abstract val stampFile: RegularFileProperty

  @TaskAction
  fun verify() {
    val dspDir = File(dspDirPath.get())
    val names = skeletonFilenames.get()
    val requiredFiles = names.flatMap { name -> listOf(File(dspDir, name), File(dspDir, "$name.sha256")) }
    val missing = requiredFiles.filter { !it.isFile }
    if (missing.isNotEmpty()) {
      throw GradleException(
        "aegon: missing Hexagon DSP asset or checksum:\n  " +
          missing.joinToString("\n  ") { it.absolutePath } +
          "\nRun scripts/build-aar.sh to sync lib/, dsp/ (including .sha256), and include/.",
      )
    }
    val stampLines = mutableListOf<String>()
    for (name in names) {
      val dspFile = File(dspDir, name)
      val shaFile = File(dspDir, "$name.sha256")
      val rawText = shaFile.readText(Charsets.UTF_8).trim()
      val expectedHash = rawText.split(Regex("\\s+")).firstOrNull()?.lowercase(Locale.ROOT).orEmpty()
      if (!Regex("^[0-9a-f]{64}$").matches(expectedHash)) {
        throw GradleException("aegon: malformed SHA-256 in ${shaFile.absolutePath} (got '$rawText').")
      }
      val md = MessageDigest.getInstance("SHA-256")
      dspFile.inputStream().use { input ->
        val buf = ByteArray(65536)
        while (true) {
          val n = input.read(buf)
          if (n <= 0) break
          md.update(buf, 0, n)
        }
      }
      val actualHash = md.digest().joinToString("") { "%02x".format(it) }
      if (actualHash != expectedHash) {
        throw GradleException(
          "aegon: Hexagon DSP SHA-256 mismatch for ${dspFile.absolutePath}: " +
            "expected $expectedHash from ${shaFile.name}, got $actualHash.",
        )
      }
      stampLines.add("$name:$actualHash")
    }
    val stamp = stampFile.get().asFile
    stamp.parentFile?.mkdirs()
    stamp.writeText(stampLines.joinToString("\n", postfix = "\n"), Charsets.UTF_8)
  }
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
      abiFilters += listOf("arm64-v8a", "x86_64")
    }

    externalNativeBuild {
      cmake {
        cppFlags += listOf("-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror")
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

val repoRootDir = rootProject.projectDir.parentFile.parentFile

androidComponents {
  onVariants(selector().all()) { variant ->
    val suffix = variant.name.replaceFirstChar { it.uppercase(Locale.ROOT) }

    val attrTask = tasks.register<StageAegonAttributionTask>("stageAegonAttribution$suffix") {
      licenseFile.set(File(repoRootDir, "LICENSE"))
      val notice = File(repoRootDir, "NOTICE")
      if (notice.isFile) {
        noticeFile.set(notice)
      }
    }
    variant.sources.resources?.addGeneratedSourceDirectory(
      attrTask,
      StageAegonAttributionTask::outputDir,
    )
    tasks.matching { it.name == "source${suffix}Jar" }.configureEach {
      if (this is AbstractCopyTask) {
        from(attrTask.flatMap { it.outputDir })
      }
    }

    val dspDir = file("src/main/assets/dsp")
    val skelNames = listOf("libaegon_dsp_skel.so", "libaegon_dsp_skel_v68.so")
    val dspInputs = skelNames.flatMap { name -> listOf(File(dspDir, name), File(dspDir, "$name.sha256")) }
    val verifyDspTask = tasks.register<VerifyDspAssetTask>("verifyDspAsset$suffix") {
      dspDirPath.set(dspDir.absolutePath)
      skeletonFilenames.set(skelNames)
      sourceFiles.from(dspInputs.filter { it.isFile })
      stampFile.set(layout.buildDirectory.file("intermediates/aegon-dsp-verify/${variant.name}.sha256"))
      outputs.upToDateWhen { dspInputs.all { it.isFile } }
    }
    tasks.matching {
      it.name == "merge${suffix}Assets" || it.name == "package${suffix}Assets"
    }.configureEach {
      dependsOn(verifyDspTask)
    }
  }
}

kotlin {
  explicitApi()
  coreLibrariesVersion = "2.0.21"
  compilerOptions {
    languageVersion.set(KotlinVersion.KOTLIN_2_0)
    apiVersion.set(KotlinVersion.KOTLIN_2_0)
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
          "Zero-SDK on-device LLM inference engine for Android (Vulkan GPU, Hexagon v68/v69/v73/v75 NPU, and CPU).",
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
