import { AlertTriangle, BookMarked, Compass, FlaskConical, Ruler } from 'lucide-react';
import { SectionHeader } from '../components/ui/DataState';
import { Icon } from '../components/ui/Icon';
import { Card, MaskReveal, Skeleton } from '../components/ui/Primitives';
import { useMetricsInfo } from '../lib/api';

const METHODS: { id: string; name: string; body: string }[] = [
  {
    id: 'M1',
    name: 'REINFORCE + learned baseline',
    body: 'Speaker symbols and listener choices are sampled actions trained with the score-function gradient, a learned value baseline for variance reduction, and entropy regularisation.',
  },
  {
    id: 'M2',
    name: 'Gumbel-Softmax straight-through',
    body: 'Symbols are relaxed with the Gumbel-Softmax during training so gradients flow end-to-end; evaluation always uses hard discrete tokens.',
  },
  {
    id: 'M3',
    name: 'MAPPO / IPPO (Game 2)',
    body: 'PPO with GAE for the guide (discrete message actions) and walkers (moves). MAPPO uses a centralised critic; IPPO uses decentralised critics.',
  },
  {
    id: 'M4',
    name: 'TarMAC-style targeted attention',
    body: 'With several walkers, each walker attends over guide messages with signature/query keys so instructions can be addressed to specific recipients.',
  },
  {
    id: 'M5',
    name: 'Population training + partner resets',
    body: 'N speakers and N listeners are paired at random every batch; periodically one agent is re-initialised and must learn the community convention.',
  },
  {
    id: 'M6',
    name: 'Iterated learning',
    body: 'Each new generation imitates the previous speaker on a limited bottleneck of B examples, then fine-tunes through interaction — cultural transmission.',
  },
];

const LIMITATIONS = [
  'CUB-200-2011 factors are approximate: each species gets its dominant attribute value per group, and within-species image agreement is only about 61%.',
  'Models are small GRUs trained for minutes on CPU/GPU; conclusions may not transfer to large-scale agents.',
  'All environments are simulations; the gridworld is a 7×7 toy world with four landmarks.',
  'With 5 seeds a two-sided Wilcoxon test cannot reach p < 0.05; Tier B and Game 2 comparisons rely on bootstrap CIs.',
  'Structure metrics disagree with each other (e.g. TopSim vs PosDis); no single number measures compositionality.',
];

const CITATIONS = [
  'Brighton, H. & Kirby, S. (2006). Understanding linguistic evolution by visualizing the emergence of topographic mappings. Artificial Life, 12(2).',
  'Wah, C., Branson, S., Welinder, P., Perona, P. & Belongie, S. (2011). The Caltech-UCSD Birds-200-2011 Dataset. Caltech CNS-TR-2011-001.',
  'Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning, 8.',
  'Jang, E., Gu, S. & Poole, B. (2017). Categorical reparameterization with Gumbel-Softmax. ICLR.',
  'Lazaridou, A., Hermann, K. M., Tuyls, K. & Clark, S. (2018). Emergence of linguistic communication from referential games with symbolic and pixel input. ICLR.',
  'Das, A. et al. (2019). TarMAC: Targeted multi-agent communication. ICML.',
  'Li, F. & Bowling, M. (2019). Ease-of-teaching and language structure from emergent communication. NeurIPS.',
  'Chaabouni, R., Kharitonov, E., Bouchacourt, D., Dupoux, E. & Baroni, M. (2020). Compositionality and generalization in emergent languages. ACL.',
  'Ren, Y., Guo, S., Labeau, M., Cohen, S. B. & Kirby, S. (2020). Compositional languages emerge in a neural iterated learning model. ICLR.',
  'Yu, C. et al. (2022). The surprising effectiveness of PPO in cooperative multi-agent games. NeurIPS Datasets & Benchmarks.',
  'Chaabouni, R. et al. (2022). Emergent communication at scale. ICLR.',
  'Kharitonov, E., Chaabouni, R., Bouchacourt, D. & Baroni, M. (2019). EGG: a toolkit for research on Emergence of lanGuage in Games. EMNLP (demo). Consulted for reference; no code copied.',
];

export function AboutPage() {
  const metrics = useMetricsInfo();

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="ABOUT • METHOD"
        title="How LEXICON Works"
        description="Plain-language notes on the games, the learning methods, the metrics, and the limits of what these experiments can show."
      />

      <MaskReveal>
        <div className="grid gap-4 md:grid-cols-2">
          <Card className="space-y-2">
            <div className="flex items-center gap-2">
              <Icon icon={FlaskConical} size={20} />
              <h2 className="text-base font-semibold">Game 1 — Referential game</h2>
            </div>
            <p className="text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
              A speaker sees a target and sends a message of up to L symbols from a vocabulary of V.
              A listener sees the message and C candidates and must pick the target. Both share a
              reward of 1 for a correct pick. Tier A uses 4-attribute × 8-value symbolic objects;
              Tier B uses frozen ResNet-50 features of real CUB-200-2011 bird photos with
              species-disjoint splits.
            </p>
          </Card>
          <Card className="space-y-2">
            <div className="flex items-center gap-2">
              <Icon icon={Compass} size={20} />
              <h2 className="text-base font-semibold">Game 2 — Guide-and-navigate</h2>
            </div>
            <p className="text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
              In a 7×7 gridworld a stationary guide sees which landmark is the goal and sends
              discrete messages; one to three walkers cannot see the goal and must act on the
              messages. A step penalty rewards speed. Shuffling or zeroing messages at test time
              confirms the walkers truly rely on the channel.
            </p>
          </Card>
        </div>
      </MaskReveal>

      <MaskReveal delay={0.05}>
        <Card className="space-y-3">
          <h2 className="text-base font-semibold">Methods (all implemented from scratch in PyTorch)</h2>
          <div className="grid gap-3 sm:grid-cols-2">
            {METHODS.map((m) => (
              <div
                key={m.id}
                className="rounded-xl p-3"
                style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
              >
                <div className="text-sm font-semibold">
                  <span className="font-mono-tabular" style={{ color: 'var(--accent-primary)' }}>
                    {m.id}
                  </span>{' '}
                  {m.name}
                </div>
                <p className="mt-1 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  {m.body}
                </p>
              </div>
            ))}
          </div>
        </Card>
      </MaskReveal>

      <MaskReveal delay={0.1}>
        <Card className="space-y-3">
          <div className="flex items-center gap-2">
            <Icon icon={Ruler} size={20} />
            <h2 className="text-base font-semibold">Metrics and their pitfalls</h2>
          </div>
          {metrics.isLoading ? (
            <Skeleton className="h-48 w-full" />
          ) : (
            <div className="space-y-2.5">
              {(metrics.data?.metrics ?? []).map((m) => (
                <div
                  key={m.id}
                  className="rounded-xl p-3 text-sm"
                  style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="font-semibold">{m.name}</span>
                    <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                      range {m.range} • {m.higher_is_better ? 'higher is better' : 'lower is better'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                    {m.summary}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed" style={{ color: 'var(--status-warning)' }}>
                    Pitfall: {m.pitfall}
                  </p>
                </div>
              ))}
            </div>
          )}
        </Card>
      </MaskReveal>

      <MaskReveal delay={0.14}>
        <Card className="space-y-2">
          <div className="flex items-center gap-2">
            <Icon icon={AlertTriangle} size={20} />
            <h2 className="text-base font-semibold">Limitations</h2>
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-sm" style={{ color: 'var(--text-secondary)' }}>
            {LIMITATIONS.map((l) => (
              <li key={l.slice(0, 24)}>{l}</li>
            ))}
          </ul>
        </Card>
      </MaskReveal>

      <MaskReveal delay={0.18}>
        <Card className="space-y-2">
          <div className="flex items-center gap-2">
            <Icon icon={BookMarked} size={20} />
            <h2 className="text-base font-semibold">References</h2>
          </div>
          <ol className="list-decimal space-y-1.5 pl-5 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
            {CITATIONS.map((c) => (
              <li key={c.slice(0, 30)}>{c}</li>
            ))}
          </ol>
        </Card>
      </MaskReveal>
    </div>
  );
}
