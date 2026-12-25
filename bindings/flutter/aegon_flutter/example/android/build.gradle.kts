val aegonMavenRepo: String? =
  (
    project.findProperty("aegonMavenRepo")?.toString()
      ?: System.getenv("AEGON_MAVEN_REPO")
    )
    ?.trim()
    ?.takeIf { it.isNotEmpty() }

allprojects {
  repositories {
    if (aegonMavenRepo != null) {
      maven { url = uri(aegonMavenRepo) }
    }
    google()
    mavenCentral()
  }
}

val newBuildDir: Directory =
  rootProject.layout.buildDirectory
    .dir("../../build")
    .get()
rootProject.layout.buildDirectory.value(newBuildDir)

subprojects {
  val newSubprojectBuildDir: Directory = newBuildDir.dir(project.name)
  project.layout.buildDirectory.value(newSubprojectBuildDir)
}
subprojects {
  project.evaluationDependsOn(":app")
}

tasks.register<Delete>("clean") {
  delete(rootProject.layout.buildDirectory)
}
