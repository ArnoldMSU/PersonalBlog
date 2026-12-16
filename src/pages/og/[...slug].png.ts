import type { APIRoute, GetStaticPaths } from 'astro';
import { ogRoutes } from '../../og/routes';
import { ogPng, type OgInput } from '../../og/render';

export const getStaticPaths: GetStaticPaths = async () =>
  (await ogRoutes()).map((r) => ({ params: { slug: r.slug }, props: { input: r.input } }));

export const GET: APIRoute = ({ props }) =>
  new Response(ogPng((props as { input: OgInput }).input) as BodyInit, { headers: { 'Content-Type': 'image/png' } });
