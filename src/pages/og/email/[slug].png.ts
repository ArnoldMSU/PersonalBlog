/** Newsletter banners: /og/email/<post slug>.png, the post's geometry figure without text. */
import type { APIRoute, GetStaticPaths } from 'astro';
import { getPosts } from '../../../lib/content';
import { figurePng } from '../../../og/render';
import type { OgShape } from '../../../og/geometry';

const visualShape: Record<string, OgShape> = { wind: 'torus', klein: 'klein', hopf: 'hopf', inn: 'inn' };

export const getStaticPaths: GetStaticPaths = async () =>
  (await getPosts()).map((p) => ({ params: { slug: p.id }, props: { shape: visualShape[p.data.coverVisual ?? ''] ?? 'torus' } }));

export const GET: APIRoute = ({ props }) =>
  new Response(figurePng((props as { shape: OgShape }).shape) as BodyInit, { headers: { 'Content-Type': 'image/png' } });
