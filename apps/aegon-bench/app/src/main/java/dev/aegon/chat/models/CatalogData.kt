package dev.aegon.chat.models

data class CatalogFile(
  val name: String,
  val url: String,
  val sizeBytes: Long,
  val sha256: String,
)

data class CatalogDrafter(
  val kind: String,
  val dirName: String,
  val config: CatalogFile,
  val weights: CatalogFile,
)

data class CatalogModel(
  val id: String,
  val name: String,
  val family: String,
  val repo: String,
  val quant: String,
  val tier: String,
  val minRamGb: Int,
  val file: CatalogFile,
  val hasVision: Boolean,
  val isMoE: Boolean,
  val vulkanOnly: Boolean,
  val supportsLoops: Boolean,
  val drafter: CatalogDrafter? = null,
  val formerFileNames: List<String> = emptyList(),
)

object CatalogData {
  val LFM3_1_7B = CatalogModel(
    id = "lfm3-1.7b",
    name = "LFM3-1.7B",
    family = "lfm3",
    repo = "AegonInfer/LFM3-1.7B-XS-aegon",
    quant = "q4",
    tier = "XS",
    minRamGb = 6,
    file = CatalogFile(
      name = "LFM3-1.7B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/LFM3-1.7B-XS-aegon/resolve/main/LFM3-1.7B-XS.aegon",
      sizeBytes = 979953792L,
      sha256 = "494325178fe38bf4fd8cca35749993b7624d3439a85f84d31f69b0051f8c731a",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    drafter = CatalogDrafter(
      kind = "lfm3_dspark",
      dirName = "drafter",
      config = CatalogFile(
        name = "config.json",
        url = "https://huggingface.co/AegonInfer/LFM3-1.7B-XS-aegon/resolve/main/drafter/config.json",
        sizeBytes = 830L,
        sha256 = "b269559309577e43e5ee58ea03f7e53429cf56774615453a258b9331afc29320",
      ),
      weights = CatalogFile(
        name = "model.safetensors",
        url = "https://huggingface.co/AegonInfer/LFM3-1.7B-XS-aegon/resolve/main/drafter/model.safetensors",
        sizeBytes = 655422810L,
        sha256 = "151e206e98a02544d33aa26771c7819042bb0800e18d97943de9fabcdf170f39",
      ),
    ),
    formerFileNames = listOf(
      "LFM3-1.7B-S.aegon",
    ),
  )

  val MINICPM5_2B = CatalogModel(
    id = "minicpm5-2b",
    name = "MiniCPM5-2B",
    family = "minicpm5",
    repo = "AegonInfer/MiniCPM5-2B-XS-aegon",
    quant = "q4",
    tier = "XS",
    minRamGb = 6,
    file = CatalogFile(
      name = "MiniCPM5-2B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/MiniCPM5-2B-XS-aegon/resolve/main/MiniCPM5-2B-XS.aegon",
      sizeBytes = 1419352320L,
      sha256 = "36fb101bea9e1f23b745bad35e9bb765928d84f6a0bd3a8acb0634eb7aa1cd1c",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    formerFileNames = listOf(
      "MiniCPM5-2B-S.aegon",
    ),
  )

  val NEMOTRON_DORY2_0_4B_XS = CatalogModel(
    id = "nemotron-dory2.0-4b-xs",
    name = "Nemotron-Dory2.0-4B (XS)",
    family = "dory2",
    repo = "AegonInfer/Nemotron-Dory2.0-4B-XS-aegon",
    quant = "fitq",
    tier = "XS",
    minRamGb = 6,
    file = CatalogFile(
      name = "Nemotron-Dory2.0-4B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Nemotron-Dory2.0-4B-XS-aegon/resolve/main/Nemotron-Dory2.0-4B-XS.aegon",
      sizeBytes = 1489152768L,
      sha256 = "840c61afe76bb344ae087dbbba9a5e40c643674d947a20a6a76c8eab4192ca34",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = true,
    formerFileNames = listOf(
      "Nemotron-Dory2.0-4B-S.aegon",
    ),
  )

  val QWEN3_5_2B = CatalogModel(
    id = "qwen3.5-2b",
    name = "Qwen3.5-2B",
    family = "qwen35",
    repo = "AegonInfer/Qwen3.5-2B-XS-aegon",
    quant = "q4",
    tier = "XS",
    minRamGb = 6,
    file = CatalogFile(
      name = "Qwen3.5-2B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/Qwen3.5-2B-XS.aegon",
      sizeBytes = 1734380800L,
      sha256 = "1a9d491c99370848901b728df9f2d71c00ffec6a4cb3ffa90cd20a05bd35791d",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    drafter = CatalogDrafter(
      kind = "qwen_mtp",
      dirName = "drafter",
      config = CatalogFile(
        name = "config.json",
        url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/drafter/config.json",
        sizeBytes = 2908L,
        sha256 = "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
      ),
      weights = CatalogFile(
        name = "mtp.safetensors",
        url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/drafter/mtp.safetensors",
        sizeBytes = 121658032L,
        sha256 = "06feba6e547a72b1c40798be0c57e6156e89a860c3e2bb62ce2d54f104b8d017",
      ),
    ),
    formerFileNames = listOf(
      "Qwen3.5-2B-S.aegon",
    ),
  )

  val QWEN3_5_4B_XS = CatalogModel(
    id = "qwen3.5-4b-xs",
    name = "Qwen3.5-4B (XS)",
    family = "qwen35",
    repo = "AegonInfer/Qwen3.5-4B-XS-aegon",
    quant = "fitq",
    tier = "XS",
    minRamGb = 6,
    file = CatalogFile(
      name = "Qwen3.5-4B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-4B-XS-aegon/resolve/main/Qwen3.5-4B-XS.aegon",
      sizeBytes = 2170186752L,
      sha256 = "4b134d61567c360703c87f2c4260cd3db5830f7186cf157bf47de477e93ba6cc",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    formerFileNames = listOf(
      "Qwen3.5-4B-S.aegon",
    ),
  )

  val GEMMA_4_E2B_XS = CatalogModel(
    id = "gemma-4-e2b-xs",
    name = "Gemma 4 E2B (XS)",
    family = "gemma4",
    repo = "AegonInfer/Gemma-4-E2B-XS-aegon",
    quant = "fitq",
    tier = "XS",
    minRamGb = 6,
    file = CatalogFile(
      name = "Gemma-4-E2B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-XS-aegon/resolve/main/Gemma-4-E2B-XS.aegon",
      sizeBytes = 2495844736L,
      sha256 = "ad91119893e480a9fe9b5206d42030b41c61105b92248d2c4ba407069acbd285",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    formerFileNames = listOf(
      "Gemma-4-E2B-S.aegon",
    ),
  )

  val GRANITE_4_2_3B = CatalogModel(
    id = "granite-4.2-3b",
    name = "Granite 4.2 3B",
    family = "granite4",
    repo = "AegonInfer/Granite-4.2-3B-S-aegon",
    quant = "q4",
    tier = "S",
    minRamGb = 8,
    file = CatalogFile(
      name = "Granite-4.2-3B-S.aegon",
      url = "https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/Granite-4.2-3B-S.aegon",
      sizeBytes = 2061488128L,
      sha256 = "05a55c130ce3abb01f176d330aa4423ca94a3aed683db0b6611ee267657d11b7",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    drafter = CatalogDrafter(
      kind = "dflash",
      dirName = "drafter",
      config = CatalogFile(
        name = "config.json",
        url = "https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/drafter/config.json",
        sizeBytes = 1789L,
        sha256 = "9a4ef5e059bf9abbc91961118228ab8e0fbe951567b0096eb9ad0b996aaf281a",
      ),
      weights = CatalogFile(
        name = "model.safetensors",
        url = "https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/drafter/model.safetensors",
        sizeBytes = 1503821448L,
        sha256 = "c351be4ef2ceccf210960d211aec3787073f36f71dce7d8d67e67b8d2daddc33",
      ),
    ),
  )

  val GEMMA_4_E4B_S = CatalogModel(
    id = "gemma-4-e4b-s",
    name = "Gemma 4 E4B (S)",
    family = "gemma4",
    repo = "AegonInfer/Gemma-4-E4B-S-aegon",
    quant = "fitq",
    tier = "S",
    minRamGb = 8,
    file = CatalogFile(
      name = "Gemma-4-E4B-S.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E4B-S-aegon/resolve/main/Gemma-4-E4B-S.aegon",
      sizeBytes = 3580476032L,
      sha256 = "0cea853cdaf76a7b7789194b6f8dbe111a4e08456c967bafa2731098cc905cb6",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    formerFileNames = listOf(
      "Gemma-4-E4B-M.aegon",
    ),
  )

  val MINICPM5_15B_A2_5B_S = CatalogModel(
    id = "minicpm5-15b-a2.5b-s",
    name = "MiniCPM5-15B-A2.5B (S)",
    family = "minicpm5",
    repo = "AegonInfer/MiniCPM5-15B-A2.5B-S-aegon",
    quant = "fitq",
    tier = "S",
    minRamGb = 8,
    file = CatalogFile(
      name = "MiniCPM5-15B-A2.5B-S.aegon",
      url = "https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-S-aegon/resolve/main/MiniCPM5-15B-A2.5B-S.aegon",
      sizeBytes = 4379146240L,
      sha256 = "5adbb0135da60a9c39270996d221cd45fdde281564dc3a794a52fe7869d264de",
    ),
    hasVision = false,
    isMoE = true,
    vulkanOnly = false,
    supportsLoops = false,
  )

  val NEMOTRON_DORY2_0_4B = CatalogModel(
    id = "nemotron-dory2.0-4b",
    name = "Nemotron-Dory2.0-4B",
    family = "dory2",
    repo = "AegonInfer/Nemotron-Dory2.0-4B-M-aegon",
    quant = "q4",
    tier = "M",
    minRamGb = 12,
    file = CatalogFile(
      name = "Nemotron-Dory2.0-4B-M.aegon",
      url = "https://huggingface.co/AegonInfer/Nemotron-Dory2.0-4B-M-aegon/resolve/main/Nemotron-Dory2.0-4B-M.aegon",
      sizeBytes = 2282417792L,
      sha256 = "956dd20a4c84b59839ef31374ad067167fcfe451e3c9916a3d7b4728e4243e0b",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = true,
  )

  val GEMMA_4_E2B = CatalogModel(
    id = "gemma-4-e2b",
    name = "Gemma 4 E2B",
    family = "gemma4",
    repo = "AegonInfer/Gemma-4-E2B-M-aegon",
    quant = "q4",
    tier = "M",
    minRamGb = 12,
    file = CatalogFile(
      name = "Gemma-4-E2B-M.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/Gemma-4-E2B-M.aegon",
      sizeBytes = 2952169344L,
      sha256 = "ec927488dc9b6107f8c76b445edcbe60cec218f45a0bda723aefc0254b18d299",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    drafter = CatalogDrafter(
      kind = "gemma_assistant",
      dirName = "drafter",
      config = CatalogFile(
        name = "config.json",
        url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/drafter/config.json",
        sizeBytes = 2356L,
        sha256 = "5d01e9f3f8e969aa8147201a26e849c05446c7c746fa918101ed0622b201db15",
      ),
      weights = CatalogFile(
        name = "model.safetensors",
        url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/drafter/model.safetensors",
        sizeBytes = 157565344L,
        sha256 = "28b11aa1fef73e655107984e0024ed1b149df4b8b36dcb95f27cca603eabc960",
      ),
    ),
  )

  val GRANITE_4_2_8B_M = CatalogModel(
    id = "granite-4.2-8b-m",
    name = "Granite 4.2 8B (M)",
    family = "granite4",
    repo = "AegonInfer/Granite-4.2-8B-M-aegon",
    quant = "fitq",
    tier = "M",
    minRamGb = 12,
    file = CatalogFile(
      name = "Granite-4.2-8B-M.aegon",
      url = "https://huggingface.co/AegonInfer/Granite-4.2-8B-M-aegon/resolve/main/Granite-4.2-8B-M.aegon",
      sizeBytes = 2962978816L,
      sha256 = "dee10f5939f8ae36e8565553dea62e5520427a867888e47677f2e7bac25590f3",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
  )

  val QWEN3_5_4B = CatalogModel(
    id = "qwen3.5-4b",
    name = "Qwen3.5-4B",
    family = "qwen35",
    repo = "AegonInfer/Qwen3.5-4B-M-aegon",
    quant = "q4",
    tier = "M",
    minRamGb = 12,
    file = CatalogFile(
      name = "Qwen3.5-4B-M.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-4B-M-aegon/resolve/main/Qwen3.5-4B-M.aegon",
      sizeBytes = 3056677888L,
      sha256 = "16fe96c39b6869fe50547e9a3f61ea86dfa22dc7dde703a632128ab94c6432a9",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    drafter = CatalogDrafter(
      kind = "qwen_mtp",
      dirName = "drafter",
      config = CatalogFile(
        name = "config.json",
        url = "https://huggingface.co/AegonInfer/Qwen3.5-4B-M-aegon/resolve/main/drafter/config.json",
        sizeBytes = 3161L,
        sha256 = "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
      ),
      weights = CatalogFile(
        name = "mtp.safetensors",
        url = "https://huggingface.co/AegonInfer/Qwen3.5-4B-M-aegon/resolve/main/drafter/mtp.safetensors",
        sizeBytes = 241200832L,
        sha256 = "7e42172e7451bc3a522d986eb15fac88780dc7f7c4c8832dd5844603b590ee35",
      ),
    ),
  )

  val MINICPM5_15B_A2_5B_M = CatalogModel(
    id = "minicpm5-15b-a2.5b-m",
    name = "MiniCPM5-15B-A2.5B (M)",
    family = "minicpm5",
    repo = "AegonInfer/MiniCPM5-15B-A2.5B-M-aegon",
    quant = "fitq",
    tier = "M",
    minRamGb = 12,
    file = CatalogFile(
      name = "MiniCPM5-15B-A2.5B-M.aegon",
      url = "https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-M-aegon/resolve/main/MiniCPM5-15B-A2.5B-M.aegon",
      sizeBytes = 5397608448L,
      sha256 = "47453191eb0d48c67a7067e09b18aa52b76af394a1bc65057d57efebe7911cdb",
    ),
    hasVision = false,
    isMoE = true,
    vulkanOnly = false,
    supportsLoops = false,
  )

  val QWEN4_35B_A3B_M = CatalogModel(
    id = "qwen4-35b-a3b-m",
    name = "Qwen4-35B-A3B (M)",
    family = "qwen4",
    repo = "AegonInfer/Qwen4-35B-A3B-M-aegon",
    quant = "fitq",
    tier = "M",
    minRamGb = 12,
    file = CatalogFile(
      name = "Qwen4-35B-A3B-M.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen4-35B-A3B-M-aegon/resolve/main/Qwen4-35B-A3B-M.aegon",
      sizeBytes = 17260485888L,
      sha256 = "3cb57fc6b7b341d3d6db7a353dd4403298157a0727479fadcfbaed9b199a6421",
    ),
    hasVision = false,
    isMoE = true,
    vulkanOnly = false,
    supportsLoops = false,
  )

  val GEMMA_4_E4B = CatalogModel(
    id = "gemma-4-e4b",
    name = "Gemma 4 E4B",
    family = "gemma4",
    repo = "AegonInfer/Gemma-4-E4B-L-aegon",
    quant = "q4",
    tier = "L",
    minRamGb = 12,
    file = CatalogFile(
      name = "Gemma-4-E4B-L.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E4B-L-aegon/resolve/main/Gemma-4-E4B-L.aegon",
      sizeBytes = 4549076608L,
      sha256 = "a6cec0c4d144ee0f3e5986dbec13d314eb88e8b2de5043343a9cddc5b4241fea",
    ),
    hasVision = true,
    isMoE = false,
    vulkanOnly = false,
    supportsLoops = false,
    drafter = CatalogDrafter(
      kind = "gemma_assistant",
      dirName = "drafter",
      config = CatalogFile(
        name = "config.json",
        url = "https://huggingface.co/AegonInfer/Gemma-4-E4B-L-aegon/resolve/main/drafter/config.json",
        sizeBytes = 2356L,
        sha256 = "190a55c13f78f2634134a2a9dfc75a58489bc14513d767a16a20272d7fadbbae",
      ),
      weights = CatalogFile(
        name = "model.safetensors",
        url = "https://huggingface.co/AegonInfer/Gemma-4-E4B-L-aegon/resolve/main/drafter/model.safetensors",
        sizeBytes = 159138208L,
        sha256 = "9d0e2053067590cae9a8f4fcc57eefbe20dff90599360458ebd451e5cb5c947d",
      ),
    ),
  )

  val GRANITE_4_2_8B = CatalogModel(
    id = "granite-4.2-8b",
    name = "Granite 4.2 8B",
    family = "granite4",
    repo = "AegonInfer/Granite-4.2-8B-L-aegon",
    quant = "q4",
    tier = "L",
    minRamGb = 12,
    file = CatalogFile(
      name = "Granite-4.2-8B-L.aegon",
      url = "https://huggingface.co/AegonInfer/Granite-4.2-8B-L-aegon/resolve/main/Granite-4.2-8B-L.aegon",
      sizeBytes = 4948584448L,
      sha256 = "fb5409602a4e8d2906842f448a4682003b24f8d419e641d1b75902338179a2a8",
    ),
    hasVision = false,
    isMoE = false,
    vulkanOnly = true,
    supportsLoops = false,
  )

  val MINICPM5_15B_A2_5B_L = CatalogModel(
    id = "minicpm5-15b-a2.5b-l",
    name = "MiniCPM5-15B-A2.5B (L)",
    family = "minicpm5",
    repo = "AegonInfer/MiniCPM5-15B-A2.5B-L-aegon",
    quant = "fitq",
    tier = "L",
    minRamGb = 16,
    file = CatalogFile(
      name = "MiniCPM5-15B-A2.5B-L.aegon",
      url = "https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-L-aegon/resolve/main/MiniCPM5-15B-A2.5B-L.aegon",
      sizeBytes = 6835271680L,
      sha256 = "cd68377d090e2cab2bbab7c8c292adbe432eb8f9c15ea39a4b79a03953592f15",
    ),
    hasVision = false,
    isMoE = true,
    vulkanOnly = false,
    supportsLoops = false,
  )

  val QWEN4_35B_A3B = CatalogModel(
    id = "qwen4-35b-a3b",
    name = "Qwen4-35B-A3B",
    family = "qwen4",
    repo = "AegonInfer/Qwen4-35B-A3B-L-aegon",
    quant = "fitq",
    tier = "L",
    minRamGb = 12,
    file = CatalogFile(
      name = "Qwen4-35B-A3B-L.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen4-35B-A3B-L-aegon/resolve/main/Qwen4-35B-A3B-L.aegon",
      sizeBytes = 18471394560L,
      sha256 = "6a24b197734d3be68410d99db9236b7323c64d89342bdf2d83a40be6211c1d91",
    ),
    hasVision = false,
    isMoE = true,
    vulkanOnly = false,
    supportsLoops = false,
  )

  val ALL: List<CatalogModel> = listOf(
    LFM3_1_7B,
    MINICPM5_2B,
    NEMOTRON_DORY2_0_4B_XS,
    QWEN3_5_2B,
    QWEN3_5_4B_XS,
    GEMMA_4_E2B_XS,
    GRANITE_4_2_3B,
    GEMMA_4_E4B_S,
    MINICPM5_15B_A2_5B_S,
    NEMOTRON_DORY2_0_4B,
    GEMMA_4_E2B,
    GRANITE_4_2_8B_M,
    QWEN3_5_4B,
    MINICPM5_15B_A2_5B_M,
    QWEN4_35B_A3B_M,
    GEMMA_4_E4B,
    GRANITE_4_2_8B,
    MINICPM5_15B_A2_5B_L,
    QWEN4_35B_A3B,
  )
}
