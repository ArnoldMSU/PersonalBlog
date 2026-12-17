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
    slug: 'optimizer-geometry',
    category: 'Research',
    title: 'What surface does',
    titleMuted: 'your optimizer descend?',
    excerpt: 'Gradient descent follows the normals of the loss surface. Every optimizer changes those normals, so it walks on a different surface. For momentum that surface is a blurred copy of the loss.',
    cover: '/images/upcoming/optimizer-geometry.svg',
    coverAlt: 'A wireframe surface that morphs a rippled loss in front into a smooth orange bowl at the back, with a path sliding down the smooth bowl into the deepest well.',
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
