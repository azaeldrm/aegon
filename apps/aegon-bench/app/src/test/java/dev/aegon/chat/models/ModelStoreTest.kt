package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ModelStoreTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private lateinit var modelsDir: File
  private lateinit var externalDir: File
  private lateinit var activePref: InMemoryActiveModelPreference
  private lateinit var store: ModelStore

  @Before
  fun setUp() {
    modelsDir = tempFolder.newFolder("models")
    externalDir = tempFolder.newFolder("external")
    activePref = InMemoryActiveModelPreference()
    store = ModelStore(
      modelsDir = modelsDir,
      externalDevDir = externalDir,
      activePreference = activePref,
    )
  }

  @Test
  fun listsAegonFilesOnlyAndSafelyIgnoresLegacyGgufPartAndSidecars() {
    File(modelsDir, "Gemma-4-E2B-M.aegon").writeBytes(ByteArray(512))
    File(modelsDir, "Qwen4-35B-A3B-Q2_G32.aegon").writeBytes(ByteArray(2048))
    File(modelsDir, "gemma-4-E2B-it-Q4_K_M.gguf").writeBytes(ByteArray(1024))
    File(modelsDir, "Qwen3.5-2B-mmproj-F16.gguf").writeBytes(ByteArray(512))
    File(modelsDir, "Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf").writeBytes(ByteArray(1000))
    File(modelsDir, "Qwen3.5-2B-S.aegon.part").writeBytes(ByteArray(256))
    File(modelsDir, "Qwen3.5-2B-S.aegon.part.meta").writeText("url=https://example.com/a.aegon\n")
    File(modelsDir, ".hidden.aegon").writeBytes(ByteArray(100))
    File(modelsDir, "notes.txt").writeText("ignore me")

    val installed = store.listInstalled()
    assertEquals(2, installed.size)

    val byName = installed.associateBy { it.fileName }
    val aegon = byName["Gemma-4-E2B-M.aegon"]!!
    assertEquals(ModelFormat.AEGON, aegon.format)
    assertEquals(512L, aegon.sizeBytes)
    assertEquals("Gemma 4 E2B", aegon.familyLabel)
    assertEquals("q4", aegon.quantTag)
    assertEquals(ModelCatalog.GEMMA_4_E2B.id, aegon.presetId)

    val moe = byName["Qwen4-35B-A3B-Q2_G32.aegon"]!!
    assertEquals(ModelFormat.AEGON, moe.format)
    assertEquals("Qwen4-35B-A3B", moe.familyLabel)
    assertEquals("Q2_G32", moe.quantTag)
    assertEquals(ChatTemplateFamily.QWEN4, moe.templateFamily)
  }

  @Test
  fun adoptsExternalAegonModelsOnlyIgnoringGgufAndParts() {
    val extRootModel = File(externalDir, "Qwen3.5-2B-q4.aegon").apply { writeBytes(ByteArray(300)) }
    val extSubDir = File(externalDir, "models").apply { mkdirs() }
    val extSubModel = File(extSubDir, "custom-q4.aegon").apply { writeBytes(ByteArray(400)) }
    val extGguf = File(extSubDir, "legacy-Q4_K_M.gguf").apply { writeBytes(ByteArray(200)) }
    val extPart = File(externalDir, "in-progress.aegon.part").apply { writeBytes(ByteArray(100)) }

    val adoption = store.adoptExternalModels()
    assertEquals(2, adoption.adoptedFiles.size)
    assertTrue(adoption.skippedFiles.isEmpty())
    assertFalse(extRootModel.exists())
    assertFalse(extSubModel.exists())
    assertTrue("External .gguf file must be ignored", extGguf.exists())
    assertTrue("External .part file must remain untouched", extPart.exists())

    val installed = store.listInstalled()
    assertEquals(listOf("custom-q4.aegon", "Qwen3.5-2B-q4.aegon"), installed.map { it.fileName })
  }

  @Test
  fun dedupesImportTargetNamesWithoutOverwritingExistingModels() {
    val first = store.uniqueTargetFile("Qwen3.5-2B-q4.aegon")
    assertEquals("Qwen3.5-2B-q4.aegon", first.name)
    first.writeBytes(ByteArray(10))

    val second = store.uniqueTargetFile("Qwen3.5-2B-q4.aegon")
    assertEquals("Qwen3.5-2B-q4-2.aegon", second.name)
    second.writeBytes(ByteArray(10))

    val third = store.uniqueTargetFile("Qwen3.5-2B-q4.aegon")
    assertEquals("Qwen3.5-2B-q4-3.aegon", third.name)
  }

  @Test
  fun persistsAndUpdatesActiveModelSelectionAcrossDeletesAndLegacyGgufPref() {
    File(modelsDir, "legacy-old.gguf").writeBytes(ByteArray(100))
    File(modelsDir, "a-model.aegon").writeBytes(ByteArray(100))
    File(modelsDir, "b-model.aegon").writeBytes(ByteArray(200))

    activePref.setActiveModelId("legacy-old.gguf")
    assertEquals("a-model.aegon", store.activeModel()?.id)

    assertTrue(store.setActiveModel("b-model.aegon"))
    assertEquals("b-model.aegon", activePref.getActiveModelId())
    assertEquals("b-model.aegon", store.activeModel()?.id)

    assertFalse(store.setActiveModel("nonexistent.aegon"))
    assertFalse(store.setActiveModel("legacy-old.gguf"))

    assertTrue(store.deleteModel("b-model.aegon"))
    assertEquals("a-model.aegon", activePref.getActiveModelId())
    assertEquals("a-model.aegon", store.activeModel()?.id)

    val idle = store.idleState()
    assertEquals(1, idle.installed.size)
    assertNotNull(idle.activeModel)
    assertEquals("a-model.aegon", idle.activeModel!!.id)

    assertTrue(store.deleteModel("a-model.aegon"))
    assertNull(activePref.getActiveModelId())
    assertNull(store.activeModel())
  }

  @Test
  fun flagsGranite8BAsVulkanOnly() {
    File(modelsDir, "Granite-4.2-8B-L.aegon").writeBytes(ByteArray(512))
    File(modelsDir, "Qwen3.5-2B-S.aegon").writeBytes(ByteArray(512))

    val byName = store.listInstalled().associateBy { it.fileName }
    val granite8b = requireNotNull(byName["Granite-4.2-8B-L.aegon"])
    assertTrue(granite8b.vulkanOnly)
    assertEquals(ModelCatalog.GRANITE_42_8B.id, granite8b.presetId)

    val qwen2b = requireNotNull(byName["Qwen3.5-2B-S.aegon"])
    assertFalse(qwen2b.vulkanOnly)
  }

  @Test
  fun deletingAegonRemovesOnlyThatModelsDrafterAndDraftersNeverAppearInListsOrAdoption() {
    val modelA = File(modelsDir, "Qwen3.5-2B-q4.aegon").apply { writeBytes(ByteArray(512)) }
    val modelB = File(modelsDir, "Qwen3.5-2B-q4-2.aegon").apply { writeBytes(ByteArray(512)) }

    val drafterA = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q4").apply { mkdirs() }
    File(drafterA, DrafterStorage.CONFIG_FILE_NAME).writeText("{}")
    File(drafterA, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(128))
    DrafterStorage.writeCompleteMarker(drafterA)

    val drafterB = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q4-2").apply { mkdirs() }
    File(drafterB, DrafterStorage.CONFIG_FILE_NAME).writeText("{}")
    File(drafterB, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(128))
    DrafterStorage.writeCompleteMarker(drafterB)

    File(DrafterStorage.draftersRoot(modelsDir), "sneaky.aegon").writeBytes(ByteArray(64))
    val extDrafters = File(externalDir, DrafterStorage.DRAFTERS_DIR_NAME).apply { mkdirs() }
    File(extDrafters, "external.aegon").writeBytes(ByteArray(64))

    val adoption = store.adoptExternalModels()
    assertTrue("Nothing in .drafters may be adopted", adoption.adoptedFiles.isEmpty())
    assertEquals(listOf(modelA.name, modelB.name).sorted(), store.listInstalled().map { it.fileName }.sorted())

    assertTrue(store.deleteModel(modelA.name))
    assertFalse(modelA.exists())
    assertFalse("Deleted model's drafter dir must be removed", drafterA.exists())
    assertTrue("Sibling model must remain", modelB.exists())
    assertTrue("Sibling model's drafter dir must remain", drafterB.isDirectory)
    assertTrue(DrafterStorage.isCompleteDir(drafterB))
  }

  @Test
  fun moveDrafterForRenamedModelMovesCompleteDrafterAtomically() {
    val fromModel = File(modelsDir, "Qwen3.5-2B-q4-2.aegon").apply { writeBytes(ByteArray(64)) }
    val toModel = File(modelsDir, "Qwen3.5-2B-q4.aegon")

    val fromDir = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q4-2").apply { mkdirs() }
    File(fromDir, DrafterStorage.CONFIG_FILE_NAME).writeText("new-cfg")
    File(fromDir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(32) { 7 })
    DrafterStorage.writeCompleteMarker(fromDir)

    val oldToDir = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q4").apply { mkdirs() }
    File(oldToDir, DrafterStorage.CONFIG_FILE_NAME).writeText("old-cfg")

    DrafterStorage.moveDrafterForRenamedModel(fromModel, toModel)
    assertFalse(fromDir.exists())
    assertTrue(DrafterStorage.isCompleteDir(oldToDir))
    assertEquals("new-cfg", File(oldToDir, DrafterStorage.CONFIG_FILE_NAME).readText())
  }

  @Test
  fun adoptingExternalAegonDeletesOrphanedDrafterOfSameName() {
    val staleDrafter = File(DrafterStorage.draftersRoot(modelsDir), "custom-q4").apply { mkdirs() }
    File(staleDrafter, DrafterStorage.CONFIG_FILE_NAME).writeText("{}")
    File(staleDrafter, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(32))
    DrafterStorage.writeCompleteMarker(staleDrafter)

    val externalAegon = File(externalDir, "custom-q4.aegon").apply { writeBytes(ByteArray(256)) }
    val res = store.adoptExternalModels()
    assertEquals(1, res.adoptedFiles.size)
    assertFalse(externalAegon.exists())
    assertFalse("Orphaned drafter must not attach to newly adopted model", staleDrafter.exists())
  }

  @Test
  fun populatesTierShortLabelAndSupportsDynamicCatalogProvider() {
    File(modelsDir, "Gemma-4-E2B-M.aegon").writeBytes(ByteArray(128))
    File(modelsDir, "gemma-4-e2b-q4.aegon").writeBytes(ByteArray(128))
    File(modelsDir, "Dynamic-7B-L.aegon").writeBytes(ByteArray(128))

    var dynamicCatalog = ModelCatalog.presets
    val dynamicStore = ModelStore(
      modelsDir = modelsDir,
      externalDevDir = externalDir,
      activePreference = activePref,
      catalogProvider = { dynamicCatalog },
    )

    val before = dynamicStore.listInstalled().associateBy { it.fileName }
    val gemmaM = requireNotNull(before["Gemma-4-E2B-M.aegon"])
    assertEquals(ModelTier.M, gemmaM.tier)
    assertEquals("M · gemma-4-e2b", gemmaM.shortLabel)

    val gemmaLegacy = requireNotNull(before["gemma-4-e2b-q4.aegon"])
    assertNull(gemmaLegacy.tier)
    assertEquals("gemma-4-e2b · q4", gemmaLegacy.shortLabel)

    val dynBefore = requireNotNull(before["Dynamic-7B-L.aegon"])
    assertNull(dynBefore.presetId)
    assertEquals(ModelTier.L, dynBefore.tier)
    assertEquals("L", dynBefore.quantTag)
    assertFalse(dynBefore.vulkanOnly)
    assertEquals("L · dynamic-7b", dynBefore.shortLabel)

    val dynamicPreset = ModelPreset(
      id = "dynamic-7b-l",
      displayName = "Dynamic 7B (L)",
      family = ChatTemplateFamily.CHATML,
      quant = "fitq",
      fileName = "Dynamic-7B-L.aegon",
      url = "https://huggingface.co/AegonInfer/Dynamic-7B-L-aegon/resolve/main/Dynamic-7B-L.aegon",
      sizeBytes = 128L,
      vulkanOnly = true,
      tier = ModelTier.L,
      repo = "AegonInfer/Dynamic-7B-L-aegon",
    )
    dynamicCatalog = ModelCatalog.presets + dynamicPreset

    val after = dynamicStore.listInstalled().associateBy { it.fileName }
    val dynAfter = requireNotNull(after["Dynamic-7B-L.aegon"])
    assertEquals("dynamic-7b-l", dynAfter.presetId)
    assertEquals("fitq", dynAfter.quantTag)
    assertEquals(ModelTier.L, dynAfter.tier)
    assertTrue(dynAfter.vulkanOnly)
    assertEquals("L · dynamic-7b", dynAfter.shortLabel)
  }

  @Test
  fun formerFileNameMatchesNewXsPresetWithoutRenamingOnDisk() {
    val oldFile = File(modelsDir, "Qwen3.5-4B-S.aegon").apply { writeBytes(ByteArray(128)) }
    val xsPreset = ModelCatalog.QWEN_35_4B_S.copy(
      id = "qwen3.5-4b-xs",
      displayName = "Qwen3.5-4B (XS)",
      fileName = "Qwen3.5-4B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-4B-XS-aegon/resolve/main/Qwen3.5-4B-XS.aegon",
      tier = ModelTier.XS,
      minRamGb = 6,
      repo = "AegonInfer/Qwen3.5-4B-XS-aegon",
      artifacts = emptyMap(),
      formerFileNames = listOf("Qwen3.5-4B-S.aegon"),
    )
    val dynamicStore = ModelStore(
      modelsDir = modelsDir,
      externalDevDir = externalDir,
      activePreference = activePref,
      catalogProvider = { listOf(xsPreset) },
    )

    val installed = dynamicStore.listInstalled()
    assertEquals(1, installed.size)
    val item = installed.single()
    assertTrue(oldFile.exists())
    assertEquals("Qwen3.5-4B-S.aegon", item.fileName)
    assertEquals(ModelTier.XS, item.tier)
    assertEquals(xsPreset.id, item.presetId)
    assertEquals("qwen3.5-4b", item.lineName)
    assertEquals("XS · qwen3.5-4b", item.shortLabel)
  }

  @Test
  fun isInstalledMatchesOnlyExactTieredBuildAndUntieredFallback() {
    File(modelsDir, "Gemma-4-E2B-S.aegon").writeBytes(ByteArray(128))
    File(modelsDir, "Qwen4-35B-A3B-M.aegon").writeBytes(ByteArray(128))

    val installed = store.listInstalled()
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B_S, installed))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B, installed))
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.QWEN4_35B_A3B_M, installed))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.QWEN4_35B_A3B, installed))
  }
}
