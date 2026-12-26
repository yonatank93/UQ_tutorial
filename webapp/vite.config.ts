import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * Strip legacy .woff and .ttf fallbacks from KaTeX's stylesheet before Vite's CSS asset
 * bundler runs. Modern browsers supporting React 19 + ES2022 + WebGL2 natively support woff2,
 * saving ~700 KB and ~40 redundant font files in dist/assets/.
 */
function stripLegacyKatexFonts(): Plugin {
  return {
    name: 'strip-legacy-katex-fonts',
    enforce: 'pre',
    transform(code, id) {
      if (!id.endsWith('katex.min.css') && !id.endsWith('katex.css')) return null;
      return {
        code: code.replace(/,url\(fonts\/[^)]+\.(?:woff|ttf)\)\s*format\("[^"]+"\)/g, ''),
        map: null,
      };
    },
  };
}

function normalizeBasePath(raw: string | undefined): string {
  if (!raw) return './';
  const trimmed = raw.trim();
  if (!trimmed || trimmed === '.' || trimmed === './') return './';
  const cleaned = trimmed.replace(/^\/+|\/+$/g, '');
  return cleaned ? `/${cleaned}/` : '/';
}

export default defineConfig(({ command }) => ({
  plugins: [stripLegacyKatexFonts(), react()],
  base: command === 'serve' ? '/' : normalizeBasePath(process.env.VITE_BASE_PATH),
  build: {
    chunkSizeWarningLimit: 1050,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/three') || id.includes('node_modules/@react-three')) {
            return 'three-vendor';
          }
          if (id.includes('node_modules/katex')) {
            return 'katex-vendor';
          }
          if (
            id.includes('node_modules/react') ||
            id.includes('node_modules/scheduler') ||
            id.includes('node_modules/zustand')
          ) {
            return 'react-vendor';
          }
          return undefined;
        },
      },
    },
  },
}));
