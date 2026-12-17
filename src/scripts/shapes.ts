/**
 * WebGL wireframe surfaces: sphere (0), torus (1), trefoil knot (2), Klein bottle (3).
 * Used for the floating Klein bottle in the hero and the last research card.
 */
import { glProgram, type GLState } from './gl';
import { ptr, ptrWin, type Ptr } from './pointer';
import { animate } from './loop';

export const SHAPE_NAMES = ['Sphere · χ = 2', 'Torus · χ = 0', 'Trefoil knot · 3 crossings', 'Klein bottle · χ = 0'];

const VS = `precision highp float;
attribute vec3 a; uniform float SA,SB,F,AS,SC; uniform vec2 OF; uniform mat3 RM; varying float vA;
const float PI=3.14159265;
vec3 tre(float s){return vec3(sin(s)+2.*sin(2.*s),-sin(3.*s)*1.1,cos(s)-2.*cos(2.*s))*.34;}
vec3 shape(float id,vec2 uv){float u=uv.x*2.*PI,v=uv.y*2.*PI;
  if(id<.5){float ph=uv.y*PI;return vec3(sin(ph)*cos(u),cos(ph),sin(ph)*sin(u))*1.02;}
  if(id<1.5){float R=.9,r=.4;return vec3((R+r*cos(v))*cos(u),r*sin(v),(R+r*cos(v))*sin(u));}
  if(id<2.5){vec3 c=tre(u),c2=tre(u+.004);vec3 t=normalize(c2-c);vec3 b=normalize(cross(t,vec3(0.,1.,.001)));vec3 n=cross(b,t);return c+.16*(n*cos(v)+b*sin(v));}
  float cu=cos(u*.5),su=sin(u*.5);float k=2.+cu*sin(v)-su*sin(2.*v);return vec3(k*cos(u),su*sin(v)+cu*sin(2.*v),k*sin(u))*.37;}
void main(){
  float f=clamp(F*1.6-a.z*.6,0.,1.); f=f*f*f*(f*(f*6.-15.)+10.);
  vec3 p=RM*mix(shape(SA,a.xy),shape(SB,a.xy),f)*SC;
  float w=4.2-p.z;
  gl_Position=vec4(p.x*1.9/AS/w+OF.x,p.y*1.9/w+OF.y,0.,1.);
  vA=mix(.12,.78,smoothstep(5.3,3.3,w));
}`;
const FS = `precision highp float; varying float vA; uniform vec4 CR; uniform float SPLIT, RR;
void main(){vec2 f=gl_FragCoord.xy;
  // Inside the card's rounded rectangle (radius RR), with a 1px soft edge, lines turn white.
  vec2 cc=(CR.xy+CR.zw)*.5, hh=(CR.zw-CR.xy)*.5-RR; vec2 q=abs(f-cc)-hh;
  float d=length(max(q,0.))+min(max(q.x,q.y),0.)-RR;
  float ins=SPLIT*(1.-smoothstep(-.75,.75,d));
vec3 c=mix(vec3(.11,.11,.12),vec3(.97,.97,.98),ins); float a=vA*mix(1.,.9,ins); gl_FragColor=vec4(c*a,a);}`;

export interface ShapeOpts {
  shape: number; scale: number; spin: number; nu?: number; nv?: number;
  cycle?: number[]; win?: boolean;
  /** Lines turn white inside this element (the dark portrait card). */
  card?: HTMLElement | null;
  offset?: (s: GLState) => [number, number];
  /** Size factor computed per frame; overrides scale. */
  scaleFn?: () => number;
  onShape?: (k: number) => void;
}

export function mountShape(cv: HTMLCanvasElement, o: ShapeOpts) {
  const s = glProgram(cv, FS, VS, { alpha: true, premultipliedAlpha: true });
  if (!s) return;
  const gl = s.gl;
  const NU = o.nu || 240, NV = o.nv || 40, data = new Float32Array(NU * NV * 3);
  let i = 0;
  for (let y = 0; y < NV; y++) for (let x = 0; x < NU; x++) { data[i++] = x / NU; data[i++] = y / NV; data[i++] = y / NV; }
  const ix: number[] = [];
  for (let y = 0; y < NV; y++) for (let x = 0; x < NU; x++) ix.push(y * NU + x, y * NU + (x + 1) % NU);
  for (let x = 0; x < NU; x += 5) for (let y = 0; y < NV - 1; y++) ix.push(y * NU + x, (y + 1) * NU + x);
  const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const al = gl.getAttribLocation(s.p, 'a'); gl.enableVertexAttribArray(al); gl.vertexAttribPointer(al, 3, gl.FLOAT, false, 0, 0);
  const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(ix), gl.STATIC_DRAW);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const U: Record<string, WebGLUniformLocation | null> = {};
  ['SA', 'SB', 'F', 'AS', 'SC', 'OF', 'RM', 'CR', 'SPLIT', 'RR'].forEach((k) => { U[k] = s.u(k); });
  const m: Ptr = o.win ? ptrWin(cv) : ptr(cv);
  const g = { sa: o.shape, sb: o.shape, F: 1, rx: 0, ry: 0, next: 0, ci: 0, lastDown: -1, ph: Math.random() * 6 };

  animate(cv, (t) => {
    if (o.cycle) {
      if (!g.next) g.next = t + 6500;
      const click = m.down > 0 && m.down !== g.lastDown; if (click) g.lastDown = m.down;
      if (t > g.next || (click && g.F > 0.7)) {
        g.ci = (g.ci + 1) % o.cycle.length; g.sa = g.sb; g.sb = o.cycle[g.ci]; g.F = 0; g.next = t + 7000;
        o.onShape?.(g.sb);
      }
      g.F = Math.min(1, g.F + 1 / 160);
    }
    g.rx += ((m.on ? (m.y - 0.5) * 0.7 : 0) - g.rx) * 0.05; g.ry += ((m.on ? (m.x - 0.5) * 1.2 : 0) - g.ry) * 0.05;
    const ay = t * o.spin + g.ph + g.ry, ax = 0.45 + g.rx, cy = Math.cos(ay), sy = Math.sin(ay), cx = Math.cos(ax), sx = Math.sin(ax);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1f(U.SA, g.sa); gl.uniform1f(U.SB, g.sb); gl.uniform1f(U.F, g.F); gl.uniform1f(U.AS, s.W / s.H); gl.uniform1f(U.SC, o.scaleFn ? o.scaleFn() : o.scale);
    const of = o.offset ? o.offset(s) : [0, 0]; gl.uniform2f(U.OF, of[0], of[1]);
    gl.uniformMatrix3fv(U.RM, false, [cy, sx * sy, -cx * sy, 0, cx, sx, sy, -sx * cy, cx * cy]);
    if (o.card) {
      const a = cv.getBoundingClientRect(), b = o.card.getBoundingClientRect(), d = s.dpr;
      gl.uniform4f(U.CR, (b.left - a.left) * d, (a.bottom - b.bottom) * d, (b.right - a.left) * d, (a.bottom - b.top) * d); gl.uniform1f(U.SPLIT, 1);
      gl.uniform1f(U.RR, (parseFloat(getComputedStyle(o.card).borderTopLeftRadius) || 0) * d);
    } else gl.uniform1f(U.SPLIT, 0);
    gl.drawElements(gl.LINES, ix.length, gl.UNSIGNED_SHORT, 0);
  });
}

/** How far (px) the hero canvas extends below the hero section. Matches .hf in Hero.astro. */
const HERO_SPILL = 220;

/** Hero: Klein bottle floating over the portrait card; click cycles shapes. */
export function mountHeroShape(cv: HTMLCanvasElement, card: HTMLElement, label: HTMLElement | null) {
  mountShape(cv, {
    shape: 3, cycle: [3, 1, 2, 0], scale: 1.05, spin: 0.00016, card, win: true,
    // The canvas runs past the hero's bottom (and fades out there, see Hero.astro) so the figure
    // is never cut by a hard edge; keep its size as if the canvas ended at the hero.
    scaleFn: () => 1.05 * Math.max(0.5, (cv.clientHeight - HERO_SPILL) / cv.clientHeight),
    onShape: (k) => { if (label) label.textContent = SHAPE_NAMES[k]; },
    offset: () => {
      const a = cv.getBoundingClientRect(), b = card.getBoundingClientRect();
      return [((b.left - a.left) / a.width) * 2 - 1, 1 - ((b.bottom - a.top - b.height * 0.26) / a.height) * 2];
    },
  });
}
