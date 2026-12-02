import { defineConfig } from 'vite';

export default defineConfig({
  // Relative base so the build works at any path (e.g. GitHub Pages project sites).
  base: './',
  build: {
    target: 'es2022',
  },
});
