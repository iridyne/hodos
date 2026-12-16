import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

const PROVIDER_NAME = 'hodos'
const SKILL_DIR_URL = new URL('./skills/hodos/', import.meta.url)
const SKILL_BODY_URL = new URL('./skills/hodos/SKILL.md', import.meta.url)
const RESOURCE_BASE = {
  kind: 'directory',
  path: fileURLToPath(SKILL_DIR_URL),
}
const INVOCATION = { modelInvocable: true, userInvocable: true }
const DESCRIPTION =
  '临床预测多模态建模全生命周期引擎：L1 快速基线探索、L2 PyTorch/MONAI/LoRA 深度建模、L3 多文件 worktree 深磨（消融与 Ladder 抗侵蚀反馈）、数据极限雷达（CeilingMonitor）与单次核销终验。Evidence-gated clinical multimodal discovery (L1-L3), deep grinding, anti-validation-erosion defense, ceiling radar, and single-reveal confirmation.'

const CANDIDATE = {
  name: 'hodos',
  description: DESCRIPTION,
  invocation: INVOCATION,
  provider: PROVIDER_NAME,
  source: 'bundled',
  resourceBase: RESOURCE_BASE,
  rank: 600,
  locator: SKILL_BODY_URL,
}

const provider = {
  name: PROVIDER_NAME,
  list: () => Promise.resolve([CANDIDATE]),
  async get(_candidate) {
    const raw = await readFile(SKILL_BODY_URL, 'utf8')
    const content = raw.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, '')
    return {
      name: CANDIDATE.name,
      description: CANDIDATE.description,
      invocation: CANDIDATE.invocation,
      provider: CANDIDATE.provider,
      source: CANDIDATE.source,
      resourceBase: RESOURCE_BASE,
      content,
    }
  },
}

export const name = 'hodos'
export const inject = ['skills']

export function apply(ctx) {
  ctx.skills.registerProvider(() => provider)
}
