/**
 * Site-wide settings. Edit this file to change names, links and the newsletter.
 * Nothing here touches layout code.
 */
export const site = {
  /** Production URL, used for RSS, sitemap and share links. Change once the domain is set up. */
  url: 'https://solodskikh.dev',
  name: 'Kirill Solodskikh',
  /** Used in citations of posts (BibTeX, APA, Google Scholar meta tags). */
  author: { given: 'Kirill', family: 'Solodskikh', orcid: '' },
  title: 'Kirill Solodskikh — research, companies, fast AI',
  description:
    'Mathematician turned founder. Notes on research, companies, and making neural networks fast enough to run anywhere.',
  role: 'CEO, TheStage AI',
  status: 'Building TheStage AI',
  portrait: '/images/portrait.jpg',

  /** GitHub repository that holds this site and the code linked from posts. */
  repo: 'https://github.com/ArnoldMSU/PersonalBlog',
  repoBranch: 'main',

  email: 'kirill@thestage.ai',
  links: {
    linkedin: 'https://www.linkedin.com/in/kirillsolodskih',
    x: 'https://x.com/', // TODO: add the X handle, e.g. https://x.com/handle
    scholar: 'https://scholar.google.com/citations?user=Dqtt3_cAAAAJ',
    company: 'https://thestage.ai',
  },

  /**
   * Newsletter (Buttondown). `newsletterUser` is the Buttondown username: the form posts to
   * https://buttondown.com/api/emails/embed-subscribe/<user> and the archive lives at
   * https://buttondown.com/<user>. Leave empty to show the "follow via RSS" note instead.
   */
  newsletterUser: 'solodskikh',

  /**
   * The next write-up, teased on the home page while nothing is published yet.
   * Once a post with this slug is published, the normal card replaces the teaser. Set to null to hide.
   */
  upcoming: {
    slug: 'speech-compression',
    category: 'Research',
    title: 'Speech compression, part 1',
    titleMuted: 'from a vocal tract to a codec in the browser',
    excerpt: 'Classic speech codecs send a model of the vocal tract and its excitation instead of the waveform. We rebuild them stage by stage, with audio at every step, and end at a transform coder with sparse pulses that you can try in a live call.',
    cover: '/images/upcoming/speech-compression.svg',
    coverAlt: 'The source-filter chain: a pulse train, the vocal-tract envelope over the harmonics, and a room reverb, flowing into a dark card of dots that is the real spectrogram of a spoken sentence, original on the left and our 12 kbps coder on the right.',
  } as { slug: string; category: string; title: string; titleMuted?: string; excerpt: string; cover: string; coverAlt: string } | null,

  /** Custom cursor (white ring with difference blend) on devices with a mouse. */
  customCursor: true,

  /**
   * Total number of patent publications across all families (WO, EP, US, ...).
   * Shown in the Papers & Patents stats. Other stats are computed from src/data/*.yaml.
   */
  patentPublications: 17,
  patentOffices: 'WO EP US CN JP TW',
} as const;

/** Writing categories. The key is used in URLs: /writing/topic/<key>/ */
export const categories = {
  research: 'Research',
  companies: 'Companies',
  thestage: 'TheStage AI',
} as const;

export type CategoryKey = keyof typeof categories;

/** Topics in the marquee under the hero. */
export const marquee = [
  'Algebraic topology',
  'Reidemeister torsion',
  'Graph-manifolds',
  'Integrable Hamiltonian systems',
  'Integral Neural Networks',
  'Quantization',
  'Inference optimization',
  'Edge AI',
];
