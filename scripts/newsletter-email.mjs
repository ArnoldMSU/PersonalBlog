/**
 * HTML email for a new post, styled like solodskikh.dev.
 *
 * Built to survive email clients, including dark mode:
 * - Flat layout, no background colours on blocks: Gmail's dark mode inverts colours, and nested
 *   grey/white boxes turn into dark frames that eat the width on phones.
 * - One column, full width up to 560px, inline styles and tables only (Gmail, Outlook, Apple Mail).
 * - The figure is a PNG with its own grey dotted panel and rounded corners baked in
 *   (/og/email/<slug>.png), so it looks the same in light and dark.
 * - The button is an outlined pill (no fill): text and border share one colour, so whatever a
 *   client's dark mode does to that colour, they stay readable together. A filled black pill failed
 *   in Gmail iOS dark mode (it kept the fill but inverted the white text to dark).
 * - Header: round avatar (public/images/avatar-email.png, circle baked into the PNG) + name.
 * - All important content is real text, so it reads fine with images off.
 *
 * Use Buttondown's "Classic" template: it adds only the unsubscribe footer around this.
 * Its link colour (the accent) overrides <a> colours, so the button text colour also sits on an inner span.
 */

const INK = '#1d1d1f';
const INK2 = '#6e6e73';
const MUTED = '#86868b';
const LINE = '#d2d2d7';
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
  const fullTitle = [post.title, post.titleMuted].filter(Boolean).join(' ');
  const eyebrow = [CATEGORIES[post.category] || 'New note', post.minutes ? `${post.minutes} min read` : '']
    .filter(Boolean)
    .join(' · ');
  const sub = post.subtitle || '';
  const lead = post.excerpt && post.excerpt !== sub ? post.excerpt : '';

  const html = `<!-- email:solodskikh.dev -->
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;">
<tr><td align="center" style="padding:8px 0 0 0;">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;max-width:560px;">

<tr><td style="padding:0 0 32px 0;">
  <table role="presentation" cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;">
    <tr>
      <td width="44" valign="middle" style="padding:0 12px 0 0;"><a href="${site}/" style="text-decoration:none;"><img src="${site}/images/avatar-email.png" width="44" height="44" alt="Kirill Solodskikh" style="display:block;width:44px;height:44px;border:0;border-radius:50%;" /></a></td>
      <td valign="middle" style="font-family:${SANS};font-size:15px;line-height:1.3;font-weight:500;color:${INK};">
        <a href="${site}/" style="color:${INK};text-decoration:none;"><span style="color:${INK};">Kirill Solodskikh</span></a><br />
        <span style="font-family:${MONO};font-size:12px;letter-spacing:.02em;font-weight:400;color:${MUTED};">solodskikh.dev</span>
      </td>
    </tr>
  </table>
</td></tr>

<tr><td style="padding:0 0 20px 0;font-family:${MONO};font-size:12px;line-height:1.5;letter-spacing:.06em;text-transform:uppercase;color:${MUTED};">
  <span style="color:#34c759;">&#9679;</span>&nbsp; ${esc(eyebrow)}
</td></tr>

<tr><td style="padding:0 0 16px 0;">
  <h1 style="margin:0;font-family:${SANS};font-size:32px;line-height:1.1;letter-spacing:-0.03em;font-weight:500;color:${INK};">
    <a href="${url}" style="color:${INK};text-decoration:none;">${esc(post.title)}${post.titleMuted ? ` <span style="color:${MUTED};">${esc(post.titleMuted)}</span>` : ''}</a>
  </h1>
</td></tr>

${sub ? `<tr><td style="padding:0 0 28px 0;font-family:${SANS};font-size:18px;line-height:1.5;font-weight:400;color:${INK2};">${esc(sub)}</td></tr>` : ''}

<tr><td style="padding:0 0 28px 0;">
  <a href="${url}" style="display:block;text-decoration:none;"><img src="${img}" width="560" alt="${esc(fullTitle)}" style="display:block;width:100%;max-width:560px;height:auto;border:0;outline:none;" /></a>
</td></tr>

${lead ? `<tr><td style="padding:0 0 24px 0;font-family:${SANS};font-size:17px;line-height:1.6;font-weight:400;color:${INK};">${esc(lead)}</td></tr>` : ''}

<tr><td style="padding:4px 0 36px 0;">
  <table role="presentation" cellpadding="0" cellspacing="0" border="0" style="border-collapse:separate;">
    <tr><td align="center" style="border-radius:999px;border:2px solid ${INK};">
      <a href="${url}" style="display:inline-block;padding:14px 28px;font-family:${SANS};font-size:16px;line-height:1;font-weight:500;color:${INK};text-decoration:none;border-radius:999px;white-space:nowrap;"><span style="color:${INK};">Read the post &rarr;</span></a>
    </td></tr>
  </table>
</td></tr>

<tr><td style="border-top:1px solid ${LINE};padding:20px 0 0 0;font-family:${MONO};font-size:12px;line-height:1.8;letter-spacing:.02em;color:${MUTED};">
  New notes, when they&rsquo;re worth it.<br />
  <a href="${site}/" style="color:${INK2};text-decoration:underline;">solodskikh.dev</a> &nbsp;&middot;&nbsp;
  <a href="${site}/writing/" style="color:${INK2};text-decoration:underline;">Writing</a> &nbsp;&middot;&nbsp;
  <a href="${site}/papers/" style="color:${INK2};text-decoration:underline;">Papers</a> &nbsp;&middot;&nbsp;
  <a href="${site}/rss.xml" style="color:${INK2};text-decoration:underline;">RSS</a>
</td></tr>

</table>
</td></tr>
</table>`;

  // One line, no indentation: Markdown editors would read indented lines as code blocks.
  return { subject: fullTitle, body: html.replace(/\n\s*/g, ''), url };
}
