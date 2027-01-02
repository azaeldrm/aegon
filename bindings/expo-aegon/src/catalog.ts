import type { ChatTemplateFamily } from './chatTemplate';

/** One downloadable file of a speculative drafter. */
export interface AegonDrafterFile {
  /** File name inside `AegonDrafterSpec.dirName`. */
  readonly name: string;
  /** Direct HTTPS download link. */
  readonly url: string;
  /** Exact file size in bytes. */
  readonly sizeBytes: number;
  /** Lowercase hex SHA-256 of the file. */
  readonly sha256: string;
}

/** Companion drafter that speeds up decoding of one model. */
export interface AegonDrafterSpec {
  /** Drafter type; `lfm3_dspark` runs on Vulkan only. */
  readonly kind: 'gemma_assistant' | 'qwen_mtp' | 'lfm3_dspark' | 'dflash';
  /** Folder holding `files` in the model repository. On the device, use one folder per model. */
  readonly dirName: string;
  /** Files that must sit together in the folder passed to `setDraftModel`. */
  readonly files: readonly AegonDrafterFile[];
}

/** Download details and capabilities of one `.aegon` model. */
export interface AegonModelSpec {
  /** Stable catalog identifier. */
  readonly id: string;
  /** Human-readable model name. */
  readonly name: string;
  /** Chat template family, usable as `FormatChatOptions.template`. */
  readonly family: Exclude<ChatTemplateFamily, 'auto' | 'chatml'>;
  /** Hugging Face repository as `org/name`. */
  readonly repo: string;
  /** Name of the `.aegon` file. */
  readonly fileName: string;
  /** Direct HTTPS download link of the `.aegon` file. */
  readonly url: string;
  /** Exact size of the `.aegon` file in bytes. */
  readonly sizeBytes: number;
  /** Lowercase hex SHA-256 of the `.aegon` file. */
  readonly sha256: string;
  /** Quantization profile. */
  readonly quant: 'q4' | 'fitq';
  /** Architecture number stored in the `.aegon` header. */
  readonly archId: number;
  /** Smallest advertised phone RAM, in GB, the model is meant for. */
  readonly minRamGb: number;
  /** Suggested context size in tokens. */
  readonly defaultMaxCtx: number;
  /** Whether the model accepts images. */
  readonly hasVision: boolean;
  /** Whether the model is a mixture of experts streamed from storage. */
  readonly isMoE: boolean;
  /** Whether the model is too large for the Hexagon NPU and needs the `vulkan` backend. */
  readonly vulkanOnly: boolean;
  /** Whether the model supports a configurable loop count. */
  readonly supportsLoops: boolean;
  /** Phone class the model runs comfortably on: `XS` (6 GB), `S` (8 GB), `M` (12 GB) or `L` (16 GB+). */
  readonly tier: 'XS' | 'S' | 'M' | 'L';
  /** Whether the files can be downloaded publicly. */
  readonly published: boolean;
  /** Companion drafter, or `null` if the model has none. */
  readonly drafter: AegonDrafterSpec | null;
}

const REPORTED_BYTES_PER_GB = 850_000_000;
const TIER_RAM_GB = { XS: 0, S: 8, M: 12, L: 16 } as const;

/** Every catalog model, including those that are not public yet. */
export const AEGON_MODELS: readonly AegonModelSpec[] = [
  {
    id: 'lfm3-1.7b',
    name: 'LFM3-1.7B',
    family: 'lfm3',
    repo: 'AegonInfer/LFM3-1.7B-XS-aegon',
    fileName: 'LFM3-1.7B-XS.aegon',
    url: 'https://huggingface.co/AegonInfer/LFM3-1.7B-XS-aegon/resolve/main/LFM3-1.7B-XS.aegon',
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
    tier: 'XS',
    published: true,
    drafter: {
      kind: 'lfm3_dspark',
      dirName: 'drafter',
      files: [
        {
          name: 'config.json',
          url: 'https://huggingface.co/AegonInfer/LFM3-1.7B-XS-aegon/resolve/main/drafter/config.json',
          sizeBytes: 830,
          sha256: 'b269559309577e43e5ee58ea03f7e53429cf56774615453a258b9331afc29320',
        },
        {
          name: 'model.safetensors',
          url: 'https://huggingface.co/AegonInfer/LFM3-1.7B-XS-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 655422810,
          sha256: '151e206e98a02544d33aa26771c7819042bb0800e18d97943de9fabcdf170f39',
        },
      ],
    },
  },
  {
    id: 'minicpm5-2b',
    name: 'MiniCPM5-2B',
    family: 'minicpm5',
    repo: 'AegonInfer/MiniCPM5-2B-XS-aegon',
    fileName: 'MiniCPM5-2B-XS.aegon',
    url: 'https://huggingface.co/AegonInfer/MiniCPM5-2B-XS-aegon/resolve/main/MiniCPM5-2B-XS.aegon',
    sizeBytes: 1419352320,
    sha256: '36fb101bea9e1f23b745bad35e9bb765928d84f6a0bd3a8acb0634eb7aa1cd1c',
    quant: 'q4',
    archId: 4,
    minRamGb: 6,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'XS',
    published: true,
    drafter: null,
  },
  {
    id: 'nemotron-dory2.0-4b-xs',
    name: 'Nemotron-Dory2.0-4B (XS)',
    family: 'dory2',
    repo: 'AegonInfer/Nemotron-Dory2.0-4B-XS-aegon',
    fileName: 'Nemotron-Dory2.0-4B-XS.aegon',
    url: 'https://huggingface.co/AegonInfer/Nemotron-Dory2.0-4B-XS-aegon/resolve/main/Nemotron-Dory2.0-4B-XS.aegon',
    sizeBytes: 1489152768,
    sha256: '840c61afe76bb344ae087dbbba9a5e40c643674d947a20a6a76c8eab4192ca34',
    quant: 'fitq',
    archId: 5,
    minRamGb: 6,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: true,
    tier: 'XS',
    published: true,
    drafter: null,
  },
  {
    id: 'qwen3.5-2b',
    name: 'Qwen3.5-2B',
    family: 'qwen35',
    repo: 'AegonInfer/Qwen3.5-2B-XS-aegon',
    fileName: 'Qwen3.5-2B-XS.aegon',
    url: 'https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/Qwen3.5-2B-XS.aegon',
    sizeBytes: 1734380800,
    sha256: '1a9d491c99370848901b728df9f2d71c00ffec6a4cb3ffa90cd20a05bd35791d',
    quant: 'q4',
    archId: 2,
    minRamGb: 6,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'XS',
    published: true,
    drafter: {
      kind: 'qwen_mtp',
      dirName: 'drafter',
      files: [
        {
          name: 'config.json',
          url: 'https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/drafter/config.json',
          sizeBytes: 2908,
          sha256: 'ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4',
        },
        {
          name: 'mtp.safetensors',
          url: 'https://huggingface.co/AegonInfer/Qwen3.5-2B-XS-aegon/resolve/main/drafter/mtp.safetensors',
          sizeBytes: 121658032,
          sha256: '06feba6e547a72b1c40798be0c57e6156e89a860c3e2bb62ce2d54f104b8d017',
        },
      ],
    },
  },
  {
    id: 'qwen3.5-4b-xs',
    name: 'Qwen3.5-4B (XS)',
    family: 'qwen35',
    repo: 'AegonInfer/Qwen3.5-4B-XS-aegon',
    fileName: 'Qwen3.5-4B-XS.aegon',
    url: 'https://huggingface.co/AegonInfer/Qwen3.5-4B-XS-aegon/resolve/main/Qwen3.5-4B-XS.aegon',
    sizeBytes: 2170186752,
    sha256: '4b134d61567c360703c87f2c4260cd3db5830f7186cf157bf47de477e93ba6cc',
    quant: 'fitq',
    archId: 2,
    minRamGb: 6,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'XS',
    published: true,
    drafter: null,
  },
  {
    id: 'gemma-4-e2b-xs',
    name: 'Gemma 4 E2B (XS)',
    family: 'gemma4',
    repo: 'AegonInfer/Gemma-4-E2B-XS-aegon',
    fileName: 'Gemma-4-E2B-XS.aegon',
    url: 'https://huggingface.co/AegonInfer/Gemma-4-E2B-XS-aegon/resolve/main/Gemma-4-E2B-XS.aegon',
    sizeBytes: 2495844736,
    sha256: 'ad91119893e480a9fe9b5206d42030b41c61105b92248d2c4ba407069acbd285',
    quant: 'fitq',
    archId: 1,
    minRamGb: 6,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'XS',
    published: true,
    drafter: null,
  },
  {
    id: 'granite-4.2-3b',
    name: 'Granite 4.2 3B',
    family: 'granite4',
    repo: 'AegonInfer/Granite-4.2-3B-S-aegon',
    fileName: 'Granite-4.2-3B-S.aegon',
    url: 'https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/Granite-4.2-3B-S.aegon',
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
    drafter: {
      kind: 'dflash',
      dirName: 'drafter',
      files: [
        {
          name: 'config.json',
          url: 'https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/drafter/config.json',
          sizeBytes: 1789,
          sha256: '9a4ef5e059bf9abbc91961118228ab8e0fbe951567b0096eb9ad0b996aaf281a',
        },
        {
          name: 'model.safetensors',
          url: 'https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 1503821448,
          sha256: 'c351be4ef2ceccf210960d211aec3787073f36f71dce7d8d67e67b8d2daddc33',
        },
      ],
    },
  },
  {
    id: 'gemma-4-e4b-s',
    name: 'Gemma 4 E4B (S)',
    family: 'gemma4',
    repo: 'AegonInfer/Gemma-4-E4B-S-aegon',
    fileName: 'Gemma-4-E4B-S.aegon',
    url: 'https://huggingface.co/AegonInfer/Gemma-4-E4B-S-aegon/resolve/main/Gemma-4-E4B-S.aegon',
    sizeBytes: 3580476032,
    sha256: '0cea853cdaf76a7b7789194b6f8dbe111a4e08456c967bafa2731098cc905cb6',
    quant: 'fitq',
    archId: 1,
    minRamGb: 8,
    defaultMaxCtx: 4096,
    hasVision: true,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'S',
    published: true,
    drafter: null,
  },
  {
    id: 'minicpm5-15b-a2.5b-s',
    name: 'MiniCPM5-15B-A2.5B (S)',
    family: 'minicpm5',
    repo: 'AegonInfer/MiniCPM5-15B-A2.5B-S-aegon',
    fileName: 'MiniCPM5-15B-A2.5B-S.aegon',
    url: 'https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-S-aegon/resolve/main/MiniCPM5-15B-A2.5B-S.aegon',
    sizeBytes: 4379146240,
    sha256: '5adbb0135da60a9c39270996d221cd45fdde281564dc3a794a52fe7869d264de',
    quant: 'fitq',
    archId: 4,
    minRamGb: 8,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'S',
    published: true,
    drafter: null,
  },
  {
    id: 'nemotron-dory2.0-4b',
    name: 'Nemotron-Dory2.0-4B',
    family: 'dory2',
    repo: 'AegonInfer/Nemotron-Dory2.0-4B-M-aegon',
    fileName: 'Nemotron-Dory2.0-4B-M.aegon',
    url: 'https://huggingface.co/AegonInfer/Nemotron-Dory2.0-4B-M-aegon/resolve/main/Nemotron-Dory2.0-4B-M.aegon',
    sizeBytes: 2282417792,
    sha256: '956dd20a4c84b59839ef31374ad067167fcfe451e3c9916a3d7b4728e4243e0b',
    quant: 'q4',
    archId: 5,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: true,
    tier: 'M',
    published: true,
    drafter: null,
  },
  {
    id: 'gemma-4-e2b',
    name: 'Gemma 4 E2B',
    family: 'gemma4',
    repo: 'AegonInfer/Gemma-4-E2B-M-aegon',
    fileName: 'Gemma-4-E2B-M.aegon',
    url: 'https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/Gemma-4-E2B-M.aegon',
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
    drafter: {
      kind: 'gemma_assistant',
      dirName: 'drafter',
      files: [
        {
          name: 'config.json',
          url: 'https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/drafter/config.json',
          sizeBytes: 2356,
          sha256: '5d01e9f3f8e969aa8147201a26e849c05446c7c746fa918101ed0622b201db15',
        },
        {
          name: 'model.safetensors',
          url: 'https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 157565344,
          sha256: '28b11aa1fef73e655107984e0024ed1b149df4b8b36dcb95f27cca603eabc960',
        },
      ],
    },
  },
  {
    id: 'granite-4.2-8b-m',
    name: 'Granite 4.2 8B (M)',
    family: 'granite4',
    repo: 'AegonInfer/Granite-4.2-8B-M-aegon',
    fileName: 'Granite-4.2-8B-M.aegon',
    url: 'https://huggingface.co/AegonInfer/Granite-4.2-8B-M-aegon/resolve/main/Granite-4.2-8B-M.aegon',
    sizeBytes: 2962978816,
    sha256: 'dee10f5939f8ae36e8565553dea62e5520427a867888e47677f2e7bac25590f3',
    quant: 'fitq',
    archId: 4,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: false,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
    drafter: null,
  },
  {
    id: 'qwen3.5-4b',
    name: 'Qwen3.5-4B',
    family: 'qwen35',
    repo: 'AegonInfer/Qwen3.5-4B-M-aegon',
    fileName: 'Qwen3.5-4B-M.aegon',
    url: 'https://huggingface.co/AegonInfer/Qwen3.5-4B-M-aegon/resolve/main/Qwen3.5-4B-M.aegon',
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
    drafter: {
      kind: 'qwen_mtp',
      dirName: 'drafter',
      files: [
        {
          name: 'config.json',
          url: 'https://huggingface.co/AegonInfer/Qwen3.5-4B-M-aegon/resolve/main/drafter/config.json',
          sizeBytes: 3161,
          sha256: 'ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670',
        },
        {
          name: 'mtp.safetensors',
          url: 'https://huggingface.co/AegonInfer/Qwen3.5-4B-M-aegon/resolve/main/drafter/mtp.safetensors',
          sizeBytes: 241200832,
          sha256: '7e42172e7451bc3a522d986eb15fac88780dc7f7c4c8832dd5844603b590ee35',
        },
      ],
    },
  },
  {
    id: 'minicpm5-15b-a2.5b-m',
    name: 'MiniCPM5-15B-A2.5B (M)',
    family: 'minicpm5',
    repo: 'AegonInfer/MiniCPM5-15B-A2.5B-M-aegon',
    fileName: 'MiniCPM5-15B-A2.5B-M.aegon',
    url: 'https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-M-aegon/resolve/main/MiniCPM5-15B-A2.5B-M.aegon',
    sizeBytes: 5397608448,
    sha256: '47453191eb0d48c67a7067e09b18aa52b76af394a1bc65057d57efebe7911cdb',
    quant: 'fitq',
    archId: 4,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
    drafter: null,
  },
  {
    id: 'qwen4-35b-a3b-m',
    name: 'Qwen4-35B-A3B (M)',
    family: 'qwen4',
    repo: 'AegonInfer/Qwen4-35B-A3B-M-aegon',
    fileName: 'Qwen4-35B-A3B-M.aegon',
    url: 'https://huggingface.co/AegonInfer/Qwen4-35B-A3B-M-aegon/resolve/main/Qwen4-35B-A3B-M.aegon',
    sizeBytes: 17260485888,
    sha256: '3cb57fc6b7b341d3d6db7a353dd4403298157a0727479fadcfbaed9b199a6421',
    quant: 'fitq',
    archId: 3,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'M',
    published: true,
    drafter: null,
  },
  {
    id: 'gemma-4-e4b',
    name: 'Gemma 4 E4B',
    family: 'gemma4',
    repo: 'AegonInfer/Gemma-4-E4B-L-aegon',
    fileName: 'Gemma-4-E4B-L.aegon',
    url: 'https://huggingface.co/AegonInfer/Gemma-4-E4B-L-aegon/resolve/main/Gemma-4-E4B-L.aegon',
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
    drafter: {
      kind: 'gemma_assistant',
      dirName: 'drafter',
      files: [
        {
          name: 'config.json',
          url: 'https://huggingface.co/AegonInfer/Gemma-4-E4B-L-aegon/resolve/main/drafter/config.json',
          sizeBytes: 2356,
          sha256: '190a55c13f78f2634134a2a9dfc75a58489bc14513d767a16a20272d7fadbbae',
        },
        {
          name: 'model.safetensors',
          url: 'https://huggingface.co/AegonInfer/Gemma-4-E4B-L-aegon/resolve/main/drafter/model.safetensors',
          sizeBytes: 159138208,
          sha256: '9d0e2053067590cae9a8f4fcc57eefbe20dff90599360458ebd451e5cb5c947d',
        },
      ],
    },
  },
  {
    id: 'granite-4.2-8b',
    name: 'Granite 4.2 8B',
    family: 'granite4',
    repo: 'AegonInfer/Granite-4.2-8B-L-aegon',
    fileName: 'Granite-4.2-8B-L.aegon',
    url: 'https://huggingface.co/AegonInfer/Granite-4.2-8B-L-aegon/resolve/main/Granite-4.2-8B-L.aegon',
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
    drafter: null,
  },
  {
    id: 'minicpm5-15b-a2.5b-l',
    name: 'MiniCPM5-15B-A2.5B (L)',
    family: 'minicpm5',
    repo: 'AegonInfer/MiniCPM5-15B-A2.5B-L-aegon',
    fileName: 'MiniCPM5-15B-A2.5B-L.aegon',
    url: 'https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-L-aegon/resolve/main/MiniCPM5-15B-A2.5B-L.aegon',
    sizeBytes: 6835271680,
    sha256: 'cd68377d090e2cab2bbab7c8c292adbe432eb8f9c15ea39a4b79a03953592f15',
    quant: 'fitq',
    archId: 4,
    minRamGb: 16,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'L',
    published: true,
    drafter: null,
  },
  {
    id: 'qwen4-35b-a3b',
    name: 'Qwen4-35B-A3B',
    family: 'qwen4',
    repo: 'AegonInfer/Qwen4-35B-A3B-L-aegon',
    fileName: 'Qwen4-35B-A3B-L.aegon',
    url: 'https://huggingface.co/AegonInfer/Qwen4-35B-A3B-L-aegon/resolve/main/Qwen4-35B-A3B-L.aegon',
    sizeBytes: 18471394560,
    sha256: '6a24b197734d3be68410d99db9236b7323c64d89342bdf2d83a40be6211c1d91',
    quant: 'fitq',
    archId: 3,
    minRamGb: 12,
    defaultMaxCtx: 4096,
    hasVision: false,
    isMoE: true,
    vulkanOnly: false,
    supportsLoops: false,
    tier: 'L',
    published: true,
    drafter: null,
  },
];

/** Models that anyone can download. */
export const PUBLISHED_MODELS: readonly AegonModelSpec[] = AEGON_MODELS.filter(
  (model) => model.published
);

/** Return the catalog model with this `id`, or `undefined` if there is none. */
export function findModel(id: string): AegonModelSpec | undefined {
  return AEGON_MODELS.find((model) => model.id === id);
}

function compareStrength(a: AegonModelSpec, b: AegonModelSpec): number {
  return (
    TIER_RAM_GB[a.tier] - TIER_RAM_GB[b.tier] ||
    Number(a.hasVision) - Number(b.hasVision) ||
    a.sizeBytes - b.sizeBytes
  );
}

/**
 * Return the strongest published model that comfortably fits the phone, or the smallest if none does.
 * `totalRamBytes` is the total RAM reported by the system. Leave `hasHexagon` true when the
 * Hexagon NPU will be used: it skips models that only run on Vulkan.
 */
export function recommendedModel(
  totalRamBytes: number,
  hasHexagon = true
): AegonModelSpec {
  const phoneRamGb = Math.floor(totalRamBytes / REPORTED_BYTES_PER_GB);
  const candidates = PUBLISHED_MODELS.filter(
    (model) => !model.isMoE && !(hasHexagon && model.vulkanOnly)
  );
  const fitting = candidates.filter(
    (model) => phoneRamGb >= Math.max(model.minRamGb, TIER_RAM_GB[model.tier])
  );
  if (fitting.length === 0) {
    return candidates.reduce((a, b) => (b.sizeBytes < a.sizeBytes ? b : a));
  }
  return fitting.reduce((a, b) => (compareStrength(b, a) > 0 ? b : a));
}
