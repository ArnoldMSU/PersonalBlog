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
   * Newsletter form target. Leave empty until a provider is chosen.
   * Example (Buttondown): 'https://buttondown.com/api/emails/embed-subscribe/<username>'
   * The form POSTs a single `email` field.
   */
  newsletterAction: '',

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
