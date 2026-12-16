/**
 * HTML email for a new post, styled like solodskikh.dev.
 *
 * Email clients (Gmail, Outlook, Apple Mail) ignore most CSS, so this is the classic
 * recipe: nested tables, inline styles only, system fonts with Inter first, a 600px
 * column that shrinks on phones, and real text for everything important so the email
 * still reads well with images turned off. The picture is the post's social card
 * geometry figure (no text), served from the site at /og/email/<slug>.png.
 *
 * Buttondown puts this HTML inside its own frame and adds the unsubscribe footer.
 */

const C = {
  bg: '#f5f5f7',
  card: '#ffffff',
  ink: '#1d1d1f',
  ink2: '#6e6e73',
  muted: '#86868b',
  line: '#e3e3e8',
  ok: '#34c759',
};
const SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif";
const MONO = "'JetBrains Mono', SFMono-Regular, Menlo, Consolas, 'Courier New', monospace";

const CATEGORIES = { research: 'Research', companies: 'Companies', thestage: 'TheStage AI' };

const esc = (s = '') =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/**
 * @param {object} post  frontmatter plus { slug, minutes }
 * @param {string} site  e.g. https://solodskikh.dev
 */
export function renderEmail(post, site) {
  const url = `${site}/writing/${post.slug}/`;
  const img = `${site}/og/email/${post.slug}.png`;
  const label = [CATEGORIES[post.category] || 'New note', post.minutes ? `${post.minutes} min read` : '']
    .filter(Boolean)
    .join(' · ');
  const lead = post.excerpt || post.subtitle || '';
  const sub = post.excerpt && post.subtitle ? post.subtitle : '';

  const html = `<!-- email:solodskikh.dev -->
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;background:${C.bg};">
<tr><td align="center" style="padding:24px 12px;">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;max-width:600px;">

  <tr><td style="padding:0 8px 16px 8px;">
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;">
      <tr>
        <td style="font-family:${SANS};font-size:15px;font-weight:500;color:${C.ink};">
          <span style="color:${C.ok};font-size:14px;">&#9679;</span>&nbsp;Kirill Solodskikh
        </td>
        <td align="right" style="font-family:${MONO};font-size:12px;letter-spacing:.02em;color:${C.ink2};">
          <a href="${site}/" style="color:${C.ink2};text-decoration:none;">solodskikh.dev</a>
        </td>
      </tr>
    </table>
  </td></tr>

  <tr><td style="background:${C.card};border-radius:28px;padding:36px 32px 32px 32px;">
    <div style="font-family:${MONO};font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:${C.ink2};margin:0 0 18px 0;">${esc(label)}</div>
    <h1 style="margin:0 0 16px 0;font-family:${SANS};font-size:34px;line-height:1.08;letter-spacing:-0.035em;font-weight:500;color:${C.ink};">
      <a href="${url}" style="color:${C.ink};text-decoration:none;">${esc(post.title)}${post.titleMuted ? ` <span style="color:${C.muted};">${esc(post.titleMuted)}</span>` : ''}</a>
    </h1>
    ${sub ? `<p style="margin:0 0 24px 0;font-family:${SANS};font-size:17px;line-height:1.5;font-weight:400;color:${C.ink2};">${esc(sub)}</p>` : ''}
    <a href="${url}" style="display:block;text-decoration:none;margin:8px 0 24px 0;">
      <img src="${img}" width="536" alt="${esc([post.title, post.titleMuted].filter(Boolean).join(' '))}" style="display:block;width:100%;max-width:536px;height:auto;border-radius:20px;border:1px solid ${C.line};" />
    </a>
    ${lead ? `<p style="margin:0 0 28px 0;font-family:${SANS};font-size:17px;line-height:1.6;font-weight:400;color:${C.ink};">${esc(lead)}</p>` : ''}
    <table role="presentation" cellpadding="0" cellspacing="0" border="0" style="border-collapse:separate;">
      <tr><td align="center" bgcolor="${C.ink}" style="border-radius:999px;background:${C.ink};">
        <a href="${url}" style="display:inline-block;padding:15px 30px;font-family:${SANS};font-size:16px;font-weight:500;color:#ffffff;text-decoration:none;border-radius:999px;">Read the post &rarr;</a>
      </td></tr>
    </table>
  </td></tr>

  <tr><td style="padding:20px 8px 0 8px;font-family:${MONO};font-size:11px;line-height:1.7;letter-spacing:.02em;color:${C.muted};">
    New notes, when they&rsquo;re worth it. Research, companies, and making neural networks fast enough to run anywhere.<br />
    <a href="${site}/writing/" style="color:${C.ink2};">All writing</a> &nbsp;&middot;&nbsp; <a href="${site}/papers/" style="color:${C.ink2};">Papers</a> &nbsp;&middot;&nbsp; <a href="${site}/rss.xml" style="color:${C.ink2};">RSS</a>
  </td></tr>

</table>
</td></tr>
</table>`;

  const subject = [post.title, post.titleMuted].filter(Boolean).join(' ');
  // One line, no indentation: Markdown editors would read indented lines as code blocks.
  return { subject, body: html.replace(/\n\s*/g, ''), url };
}
