/// One downloadable file of a speculative drafter.
final class AegonDrafterFile {
  /// Creates a drafter file entry.
  const AegonDrafterFile({
    required this.name,
    required this.url,
    required this.sizeBytes,
    required this.sha256,
  });

  /// File name inside [AegonDrafterSpec.dirName].
  final String name;

  /// Direct HTTPS download link.
  final String url;

  /// Exact file size in bytes.
  final int sizeBytes;

  /// Lowercase hex SHA-256 of the file.
  final String sha256;
}

/// Companion drafter that speeds up decoding of one model.
final class AegonDrafterSpec {
  /// Creates a drafter specification.
  const AegonDrafterSpec({
    required this.kind,
    required this.dirName,
    required this.files,
  });

  /// Drafter type: `gemma_assistant`, `qwen_mtp`, `dflash`, or `lfm3_dspark` (Vulkan only).
  final String kind;

  /// Folder holding [files] in the model repository. On the device, use one folder per model.
  final String dirName;

  /// Files that must sit together in the folder passed to `setDraftModel`.
  final List<AegonDrafterFile> files;
}

/// Download details and capabilities of one `.aegon` model.
final class AegonModelSpec {
  /// Creates a model specification.
  const AegonModelSpec({
    required this.id,
    required this.name,
    required this.family,
    required this.repo,
    required this.fileName,
    required this.url,
    required this.sizeBytes,
    required this.sha256,
    required this.quant,
    required this.archId,
    required this.minRamGb,
    required this.defaultMaxCtx,
    required this.hasVision,
    required this.isMoE,
    required this.vulkanOnly,
    required this.supportsLoops,
    required this.tier,
    required this.published,
    this.drafter,
  });

  /// Stable catalog identifier.
  final String id;

  /// Human-readable model name.
  final String name;

  /// Chat template family, such as `gemma4` or `qwen35`.
  final String family;

  /// Hugging Face repository as `org/name`.
  final String repo;

  /// Name of the `.aegon` file.
  final String fileName;

  /// Direct HTTPS download link of the `.aegon` file.
  final String url;

  /// Exact size of the `.aegon` file in bytes.
  final int sizeBytes;

  /// Lowercase hex SHA-256 of the `.aegon` file.
  final String sha256;

  /// Quantization profile: `q4` or `q2_m`.
  final String quant;

  /// Architecture number stored in the `.aegon` header.
  final int archId;

  /// Smallest advertised phone RAM, in GB, the model is meant for.
  final int minRamGb;

  /// Suggested context size in tokens.
  final int defaultMaxCtx;

  /// Whether the model accepts images.
  final bool hasVision;

  /// Whether the model is a mixture of experts streamed from storage.
  final bool isMoE;

  /// Whether the model is too large for the Hexagon NPU and needs the `vulkan` backend.
  final bool vulkanOnly;

  /// Whether the model supports a configurable loop count.
  final bool supportsLoops;

  /// Phone class the model runs comfortably on: `S` (up to 8 GB), `M` (12 GB) or `L` (16 GB+).
  final String tier;

  /// Whether the files can be downloaded publicly.
  final bool published;

  /// Companion drafter, or `null` if the model has none.
  final AegonDrafterSpec? drafter;
}

const int _reportedBytesPerGb = 850000000;

/// Every catalog model, including those that are not public yet.
const List<AegonModelSpec> aegonModels = <AegonModelSpec>[
  AegonModelSpec(
    id: 'lfm3-1.7b',
    name: 'LFM3-1.7B',
    family: 'lfm3',
    repo: 'AegonInfer/LFM3-1.7B-aegon',
    fileName: 'LFM3-1.7B-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon',
    sizeBytes: 979953792,
    sha256: '494325178fe38bf4fd8cca35749993b7624d3439a85f84d31f69b0051f8c731a',
    quant: 'q4',
    archId: 4,
    minRamGb: 6,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'S',
    published: true,
    drafter: AegonDrafterSpec(
      kind: 'lfm3_dspark',
      dirName: 'drafter',
      files: <AegonDrafterFile>[
        AegonDrafterFile(
          name: 'config.json',
          url:
              'https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/config.json',
          sizeBytes: 830,
          sha256:
              'b269559309577e43e5ee58ea03f7e53429cf56774615453a258b9331afc29320',
        ),
        AegonDrafterFile(
          name: 'model.safetensors',
          url:
              'https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 655422810,
          sha256:
              '151e206e98a02544d33aa26771c7819042bb0800e18d97943de9fabcdf170f39',
        ),
      ],
    ),
  ),
  AegonModelSpec(
    id: 'minicpm5-2b',
    name: 'MiniCPM5-2B',
    family: 'minicpm5',
    repo: 'AegonInfer/MiniCPM5-2B-aegon',
    fileName: 'MiniCPM5-2B-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/MiniCPM5-2B-aegon/resolve/main/MiniCPM5-2B-q4.aegon',
    sizeBytes: 1419352320,
    sha256: '36fb101bea9e1f23b745bad35e9bb765928d84f6a0bd3a8acb0634eb7aa1cd1c',
    quant: 'q4',
    archId: 4,
    minRamGb: 8,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'S',
    published: true,
  ),
  AegonModelSpec(
    id: 'qwen3.5-2b',
    name: 'Qwen3.5-2B',
    family: 'qwen35',
    repo: 'AegonInfer/Qwen3.5-2B-aegon',
    fileName: 'Qwen3.5-2B-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q4.aegon',
    sizeBytes: 1734380800,
    sha256: '1a9d491c99370848901b728df9f2d71c00ffec6a4cb3ffa90cd20a05bd35791d',
    quant: 'q4',
    archId: 2,
    minRamGb: 8,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'S',
    published: true,
    drafter: AegonDrafterSpec(
      kind: 'qwen_mtp',
      dirName: 'drafter',
      files: <AegonDrafterFile>[
        AegonDrafterFile(
          name: 'config.json',
          url:
              'https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json',
          sizeBytes: 2908,
          sha256:
              'ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4',
        ),
        AegonDrafterFile(
          name: 'mtp.safetensors',
          url:
              'https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/mtp.safetensors',
          sizeBytes: 121658032,
          sha256:
              '06feba6e547a72b1c40798be0c57e6156e89a860c3e2bb62ce2d54f104b8d017',
        ),
      ],
    ),
  ),
  AegonModelSpec(
    id: 'granite-4.2-3b',
    name: 'Granite 4.2 3B',
    family: 'granite4',
    repo: 'AegonInfer/granite-4.2-3b-aegon',
    fileName: 'granite-4.2-3b-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/granite-4.2-3b-aegon/resolve/main/granite-4.2-3b-q4.aegon',
    sizeBytes: 2061488128,
    sha256: '05a55c130ce3abb01f176d330aa4423ca94a3aed683db0b6611ee267657d11b7',
    quant: 'q4',
    archId: 4,
    minRamGb: 8,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'S',
    published: true,
    drafter: AegonDrafterSpec(
      kind: 'dflash',
      dirName: 'drafter',
      files: <AegonDrafterFile>[
        AegonDrafterFile(
          name: 'config.json',
          url:
              'https://huggingface.co/AegonInfer/granite-4.2-3b-aegon/resolve/main/drafter/config.json',
          sizeBytes: 1789,
          sha256:
              '9a4ef5e059bf9abbc91961118228ab8e0fbe951567b0096eb9ad0b996aaf281a',
        ),
        AegonDrafterFile(
          name: 'model.safetensors',
          url:
              'https://huggingface.co/AegonInfer/granite-4.2-3b-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 1503821448,
          sha256:
              'c351be4ef2ceccf210960d211aec3787073f36f71dce7d8d67e67b8d2daddc33',
        ),
      ],
    ),
  ),
  AegonModelSpec(
    id: 'gemma-4-e2b',
    name: 'Gemma 4 E2B',
    family: 'gemma4',
    repo: 'AegonInfer/gemma-4-E2B-it-aegon',
    fileName: 'gemma-4-E2B-it-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/gemma-4-E2B-it-aegon/resolve/main/gemma-4-E2B-it-q4.aegon',
    sizeBytes: 2952169344,
    sha256: 'ec927488dc9b6107f8c76b445edcbe60cec218f45a0bda723aefc0254b18d299',
    quant: 'q4',
    archId: 1,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
    drafter: AegonDrafterSpec(
      kind: 'gemma_assistant',
      dirName: 'drafter',
      files: <AegonDrafterFile>[
        AegonDrafterFile(
          name: 'config.json',
          url:
              'https://huggingface.co/AegonInfer/gemma-4-E2B-it-aegon/resolve/main/drafter/config.json',
          sizeBytes: 2356,
          sha256:
              '5d01e9f3f8e969aa8147201a26e849c05446c7c746fa918101ed0622b201db15',
        ),
        AegonDrafterFile(
          name: 'model.safetensors',
          url:
              'https://huggingface.co/AegonInfer/gemma-4-E2B-it-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 157565344,
          sha256:
              '28b11aa1fef73e655107984e0024ed1b149df4b8b36dcb95f27cca603eabc960',
        ),
      ],
    ),
  ),
  AegonModelSpec(
    id: 'qwen3.5-4b',
    name: 'Qwen3.5-4B',
    family: 'qwen35',
    repo: 'AegonInfer/Qwen3.5-4B-aegon',
    fileName: 'Qwen3.5-4B-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/Qwen3.5-4B-aegon/resolve/main/Qwen3.5-4B-q4.aegon',
    sizeBytes: 3056677888,
    sha256: '16fe96c39b6869fe50547e9a3f61ea86dfa22dc7dde703a632128ab94c6432a9',
    quant: 'q4',
    archId: 2,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
    drafter: AegonDrafterSpec(
      kind: 'qwen_mtp',
      dirName: 'drafter',
      files: <AegonDrafterFile>[
        AegonDrafterFile(
          name: 'config.json',
          url:
              'https://huggingface.co/AegonInfer/Qwen3.5-4B-aegon/resolve/main/drafter/config.json',
          sizeBytes: 3161,
          sha256:
              'ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670',
        ),
        AegonDrafterFile(
          name: 'mtp.safetensors',
          url:
              'https://huggingface.co/AegonInfer/Qwen3.5-4B-aegon/resolve/main/drafter/mtp.safetensors',
          sizeBytes: 241200832,
          sha256:
              '7e42172e7451bc3a522d986eb15fac88780dc7f7c4c8832dd5844603b590ee35',
        ),
      ],
    ),
  ),
  AegonModelSpec(
    id: 'gemma-4-e4b',
    name: 'Gemma 4 E4B',
    family: 'gemma4',
    repo: 'AegonInfer/gemma-4-E4B-it-aegon',
    fileName: 'gemma-4-E4B-it-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/gemma-4-E4B-it-aegon/resolve/main/gemma-4-E4B-it-q4.aegon',
    sizeBytes: 4549076608,
    sha256: 'a6cec0c4d144ee0f3e5986dbec13d314eb88e8b2de5043343a9cddc5b4241fea',
    quant: 'q4',
    archId: 1,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'L',
    published: true,
    drafter: AegonDrafterSpec(
      kind: 'gemma_assistant',
      dirName: 'drafter',
      files: <AegonDrafterFile>[
        AegonDrafterFile(
          name: 'config.json',
          url:
              'https://huggingface.co/AegonInfer/gemma-4-E4B-it-aegon/resolve/main/drafter/config.json',
          sizeBytes: 2356,
          sha256:
              '190a55c13f78f2634134a2a9dfc75a58489bc14513d767a16a20272d7fadbbae',
        ),
        AegonDrafterFile(
          name: 'model.safetensors',
          url:
              'https://huggingface.co/AegonInfer/gemma-4-E4B-it-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 159138208,
          sha256:
              '9d0e2053067590cae9a8f4fcc57eefbe20dff90599360458ebd451e5cb5c947d',
        ),
      ],
    ),
  ),
  AegonModelSpec(
    id: 'granite-4.2-8b',
    name: 'Granite 4.2 8B',
    family: 'granite4',
    repo: 'AegonInfer/granite-4.2-8b-aegon',
    fileName: 'granite-4.2-8b-q4.aegon',
    url:
        'https://huggingface.co/AegonInfer/granite-4.2-8b-aegon/resolve/main/granite-4.2-8b-q4.aegon',
    sizeBytes: 4948584448,
    sha256: 'fb5409602a4e8d2906842f448a4682003b24f8d419e641d1b75902338179a2a8',
    quant: 'q4',
    archId: 4,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: true,
    supportsLoops: false,
    tier: 'L',
    published: true,
  ),
  AegonModelSpec(
    id: 'qwen4-35b-a3b',
    name: 'Qwen4-35B-A3B',
    family: 'qwen4',
    repo: 'AegonInfer/Qwen4-35B-A3B-aegon',
    fileName: 'Qwen4-35B-A3B-q2_m.aegon',
    url:
        'https://huggingface.co/AegonInfer/Qwen4-35B-A3B-aegon/resolve/main/Qwen4-35B-A3B-q2_m.aegon',
    sizeBytes: 23129326336,
    sha256: 'c06797e675d9897b4c90d71caac1cb86fa14d951e012446f36c1f6e0a03e9526',
    quant: 'q2_m',
    archId: 3,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
  ),
  AegonModelSpec(
    id: 'minicpm5-15b-a2.5b',
    name: 'MiniCPM5-15B-A2.5B',
    family: 'minicpm5',
    repo: 'AegonInfer/MiniCPM5-15B-A2.5B-aegon',
    fileName: 'MiniCPM5-15B-A2.5B-q2_m.aegon',
    url:
        'https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-aegon/resolve/main/MiniCPM5-15B-A2.5B-q2_m.aegon',
    sizeBytes: 5988304000,
    sha256: 'e9c5a805b8f9410c380f89d0389907f5e08817f2383c324bdaf238861a489322',
    quant: 'q2_m',
    archId: 4,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
  ),
];

/// Models that anyone can download.
final List<AegonModelSpec> publishedModels = List<AegonModelSpec>.unmodifiable(
  aegonModels.where((AegonModelSpec model) => model.published),
);

/// Returns the catalog model with this [id], or `null` if there is none.
AegonModelSpec? findModel(String id) {
  for (final AegonModelSpec model in aegonModels) {
    if (model.id == id) {
      return model;
    }
  }
  return null;
}

int _tierRamGb(String tier) => switch (tier) {
  'L' => 16,
  'M' => 12,
  _ => 0,
};

int _compareStrength(AegonModelSpec a, AegonModelSpec b) {
  final int tierDiff = _tierRamGb(a.tier).compareTo(_tierRamGb(b.tier));
  if (tierDiff != 0) {
    return tierDiff;
  }
  final int visionDiff = (a.hasVision ? 1 : 0) - (b.hasVision ? 1 : 0);
  if (visionDiff != 0) {
    return visionDiff;
  }
  return a.sizeBytes.compareTo(b.sizeBytes);
}

/// Returns the strongest published model that fits the phone, or the smallest if none does.
/// [totalRamBytes] is the total RAM reported by the system. Leave [hasHexagon] true when
/// the Hexagon NPU will be used: it skips models that only run on Vulkan.
AegonModelSpec recommendedModel(int totalRamBytes, {bool hasHexagon = true}) {
  final int phoneRamGb = totalRamBytes ~/ _reportedBytesPerGb;
  final List<AegonModelSpec> candidates = <AegonModelSpec>[
    for (final AegonModelSpec model in publishedModels)
      if (!model.isMoE && !(hasHexagon && model.vulkanOnly)) model,
  ];
  AegonModelSpec? best;
  for (final AegonModelSpec model in candidates) {
    final int tierGb = _tierRamGb(model.tier);
    final int requiredGb = model.minRamGb > tierGb ? model.minRamGb : tierGb;
    if (phoneRamGb >= requiredGb) {
      if (best == null || _compareStrength(model, best) > 0) {
        best = model;
      }
    }
  }
  if (best != null) {
    return best;
  }
  AegonModelSpec smallest = candidates.first;
  for (int i = 1; i < candidates.length; i++) {
    if (candidates[i].sizeBytes < smallest.sizeBytes) {
      smallest = candidates[i];
    }
  }
  return smallest;
}
