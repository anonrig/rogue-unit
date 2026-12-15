import { defineConfig } from "cf/config";
import * as entrypoint from "./src/index.ts" with { type: "cf-worker" };

export default defineConfig({
  worker: {
    name: "rogue-unit-playground",
    compatibilityDate: "2026-12-01",
    entrypoint,
    domains: ["rogue-unit.yagiz.co"],
    assets: {
      runWorkerFirst: ["/api/*"],
    },
  },
});
