pluginManagement {
  repositories {
    google()
    mavenCentral()
    gradlePluginPortal()
  }
}

val localRepoPath: String? =
  providers.gradleProperty("aegonLocalRepo").orNull?.trim()?.takeIf { it.isNotEmpty() }

dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  repositories {
    maven {
      url = if (localRepoPath != null) {
        uri(file(localRepoPath))
      } else {
        uri(file("../aegon-android/build/local-maven"))
      }
    }
    mavenLocal()
    google()
    mavenCentral()
  }
}

rootProject.name = "aegon-consumer-smoke"
include(":app")
