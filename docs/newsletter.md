# Newsletter (Buttondown, free plan)

Subscribers live in Buttondown (free up to 100 subscribers). Emails go out from your own domain.

## Subscribe form
The form on every page posts to `https://buttondown.com/api/emails/embed-subscribe/<newsletterUser>`
(`newsletterUser` in `src/site.config.ts`). Buttondown sends a confirmation email (double opt-in);
the site shows "check your inbox" inline. Subscribers: buttondown.com → Subscribers.

## New post → draft email (free replacement for the paid RSS-to-email add-on)
`.github/workflows/newsletter.yml` runs `scripts/newsletter-drafts.mjs` after each push to `main`
that touches `src/content/writing/`. For every published post that has no email yet it creates a
**draft** in Buttondown (title, subtitle, excerpt, "Read the post" link). Nothing is sent
automatically: open buttondown.com → Emails → Drafts, check it, press Send.

Skipped: `draft: true` posts, placeholders (title or excerpt in `[brackets]`), posts dated before
2026-12-16, and posts whose URL already appears in any Buttondown email.

Needs the repository secret `BUTTONDOWN_API_KEY` (GitHub → Settings → Secrets → Actions).
Run by hand: Actions → Newsletter drafts → Run workflow. Local check: `node scripts/newsletter-drafts.mjs --dry-run`.

## Email look
`newsletter/email.css` matches the site's colors and type. Paste it into Buttondown's design settings.
