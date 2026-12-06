import test from "node:test";
import assert from "node:assert/strict";
const { runGroqWorkflow } = await import("../src/groqWorkflow.js");
const { setWorkflowTestDependencies } = await import("../src/groqWorkflow.js");
const { updateWorkflowTestDependencies } = await import("../src/groqWorkflow.js");
import { readFile } from "node:fs/promises";
const source = JSON.parse(await readFile(new URL("./fixtures/movilidad.json", import.meta.url), "utf8"));
const generalList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-general.json", import.meta.url), "utf8"));
const diverseGeneralList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-general-diversidad.json", import.meta.url), "utf8"));
const centersList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-centros.json", import.meta.url), "utf8"));
const completeCentersList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-centros-completo.json", import.meta.url), "utf8"));
const generalRealList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-general-real.json", import.meta.url), "utf8"));
const centersRealList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-centros-real.json", import.meta.url), "utf8"));
const gardensList = JSON.parse(await readFile(new URL("./fixtures/nomenclador-jardines.json", import.meta.url), "utf8"));
const nationalLaw = JSON.parse(await readFile(new URL("./fixtures/ley_26206_educacion_nacional.json", import.meta.url), "utf8"));
const privateLaw = JSON.parse(await readFile(new URL("./fixtures/decreto_ley_3387_educacion_privada.json", import.meta.url), "utf8"));
const provincialLaw = JSON.parse(await readFile(new URL("./fixtures/ley_5381_educacion_catamarca.json", import.meta.url), "utf8"));
const coberturas636 = JSON.parse(await readFile(new URL("./fixtures/decreto_636_coberturas_actualizado_res3335.json", import.meta.url), "utf8"));
const ley26058 = JSON.parse(await readFile(new URL("./fixtures/ley_26058_educacion_tecnico_profesional.json", import.meta.url), "utf8"));
const licenciaRegression = JSON.parse(await readFile(new URL("./fixtures/regimen-licencias-regresion.json", import.meta.url), "utf8"));
const estatutoRegression = JSON.parse(await readFile(new URL("./fixtures/estatuto-3122-regresion.json", import.meta.url), "utf8"));
const consultasGenerales = JSON.parse(await readFile(new URL("./fixtures/consultas-generales-regresion.json", import.meta.url), "utf8"));
const serviciosSidca = JSON.parse(await readFile(new URL("./fixtures/servicios-sidca-regresion.json", import.meta.url), "utf8"));
const decreto533 = JSON.parse(await readFile(new URL("./fixtures/decreto-533-regresion.json", import.meta.url), "utf8"));
const licenseParticulars = JSON.parse(await readFile(new URL("./fixtures/licencias-particulares-regresion.json", import.meta.url), "utf8"));
const licenseParticularsReal = JSON.parse(await readFile(new URL("./fixtures/licencias-particulares-real.json", import.meta.url), "utf8"));
const licenseEvaluationReal = JSON.parse(await readFile(new URL("./fixtures/regimen-licencias-evaluacion-real.json", import.meta.url), "utf8"));
const examQuestions = JSON.parse(await readFile(new URL("./fixtures/rag-v32-operational-questions.json", import.meta.url), "utf8"));
const manifestV110 = JSON.parse(await readFile(new URL("./fixtures/manifest-v1.10.0-operational.json", import.meta.url), "utf8"));
const servicesCertificatesUpdated = JSON.parse(await readFile(new URL("./fixtures/servicios-certificados-actualizado.json", import.meta.url), "utf8"));
const paternityReal = JSON.parse(await readFile(new URL("./fixtures/decreto-153-paternidad-real.json", import.meta.url), "utf8"));
const licenseV111Real = JSON.parse(await readFile(new URL("./fixtures/regimen-licencias-v1.11-real.json", import.meta.url), "utf8"));
const paternityV111Real = JSON.parse(await readFile(new URL("./fixtures/decreto-153-paternidad-v1.11-real.json", import.meta.url), "utf8"));
const manifestV111Real = JSON.parse(await readFile(new URL("./fixtures/fuentes-chatbot-v1.11-real.json", import.meta.url), "utf8"));
const genericStructuredComparisonFixture = JSON.parse(await readFile(new URL("./fixtures/comparacion-estructurada-generica-derived.json", import.meta.url), "utf8"));
const licenseAuthoritiesReal = JSON.parse(await readFile(new URL("./fixtures/regimen-licencias-autoridades-real.json", import.meta.url), "utf8"));
const groqWindowsNumericDiagnostic = (await readFile(new URL("./fixtures/rag-v371-groq-windows-diagnostic.jsonl", import.meta.url), "utf8"))
  .trim().split(/\r?\n/).map((line) => JSON.parse(line));
let now = 1000;
let contents = source;
let manifest: any = { version: "1", fuentes: [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://movilidad", activo: true }] };
const requests: any[] = [];
let downloads = 0;
let mockAnswer = "El artículo 6 establece el cambio automático de suplente a interino.";
const mockClient: any = {
  chat: {
    completions: {
      create: async (request: any) => {
        requests.push(request);
        return { choices: [{ message: { content: mockAnswer }, finish_reason: "stop" }], usage: {} };
      },
    },
  },
};
setWorkflowTestDependencies({
  now: () => now,
  fetchJson: async (url) => { downloads++; if (url === "mock://manifest") return manifest; if (url === "mock://movilidad") return contents; throw new Error("unexpected URL"); },
  groqClient: mockClient,
});
process.env.SIDCA_DOCS_MANIFEST_URL = "mock://manifest";
process.env.LOCAL_RAG_CACHE_TTL_MS = "300000";
process.env.GROQ_API_KEY = "test-only";

test("pipeline operativo recupera el artículo solicitado de la fuente configurada", async () => {
  const result = await runGroqWorkflow({ pregunta: "Decreto 533/2021 artículo 6" });
  assert.equal(result.dominio, "coberturas");
  assert.ok(result.articulos.some((item) => String(item.articulo).includes("6")));
  assert.ok(result.referencias.some((item) => item.includes("533/2021")));
  assert.ok(result.busqueda.some((item) => item.text?.includes("cambios de Situación de Revista")));
  assert.match(requests[0].messages[1].content, /Decreto Acuerdo 533\/2021 Catamarca/);
  assert.match(requests[0].messages[1].content, /Artículo\/s: Decreto Artículo 6/);
});

test("caché operativa: mantiene corpus dentro del TTL y actualiza tras vencer", async () => {
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => { downloads++; return url === "mock://manifest" ? manifest : contents; }, groqClient: mockClient });
  const start = downloads;
  await runGroqWorkflow({ pregunta: "Decreto 533/2021 artículo 6" });
  const afterWarm = downloads;
  assert.ok(afterWarm > start);
  now += 1000;
  await runGroqWorkflow({ pregunta: "Decreto 533/2021 artículo 6" });
  assert.equal(downloads, afterWarm);
  now += 6 * 60 * 1000;
  manifest = { ...manifest, version: "2" };
  await runGroqWorkflow({ pregunta: "Decreto 533/2021 artículo 6" });
  assert.ok(downloads > afterWarm);
});

function configureCorpus(manifestValue: any, documentValue: unknown, options: { failManifest?: boolean; failDocument?: boolean; delay?: () => Promise<void> } = {}) {
  setWorkflowTestDependencies({
    now: () => now,
    fetchJson: async (url) => {
      downloads++;
      if (url === "mock://manifest") { if (options.failManifest) throw new Error("manifest unavailable"); return manifestValue; }
      await options.delay?.();
      if (options.failDocument) throw new Error("document unavailable");
      return documentValue;
    },
    groqClient: mockClient,
  });
}

const question = "Decreto 533/2021 artículo 6";
const oneSourceManifest = { version: "stable", fuentes: [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://movilidad", activo: true }] };

test("A1 mismo número de versión y contenido cambiado invalida respuesta", async () => {
  now += 10_000; const fresh = structuredClone(source); configureCorpus(oneSourceManifest, fresh);
  await runGroqWorkflow({ pregunta: question }); const oldContextCount = requests.length;
  now += 6 * 60_000; const changed = structuredClone(source); changed[0].contenido += " Texto agregado de fixture.";
  updateWorkflowTestDependencies({ fetchJson: async (url) => url === "mock://manifest" ? oneSourceManifest : changed }); await runGroqWorkflow({ pregunta: question });
  assert.ok(requests.length > oldContextCount); assert.match(requests.at(-1).messages[1].content, /Texto agregado de fixture/);
});

test("A2-A3 fuente desactivada se elimina del corpus y no genera contexto", async () => {
  now += 10_000; configureCorpus(oneSourceManifest, source); await runGroqWorkflow({ pregunta: question });
  now += 6 * 60_000; const disabled = { ...oneSourceManifest, fuentes: oneSourceManifest.fuentes.map((s) => ({ ...s, activo: false })) };
  updateWorkflowTestDependencies({ fetchJson: async (url) => url === "mock://manifest" ? disabled : source }); const before = requests.length; const result = await runGroqWorkflow({ pregunta: question });
  assert.equal(requests.length, before); assert.equal(result.tipo, "error");
});

test("A4 descarga parcial conserva el corpus completo previo", async () => {
  now += 10_000; const two = { ...oneSourceManifest, fuentes: [...oneSourceManifest.fuentes, { ...oneSourceManifest.fuentes[0], id: "second", url: "mock://second" }] };
  configureCorpus(two, source); await runGroqWorkflow({ pregunta: question });
  now += 6 * 60_000; updateWorkflowTestDependencies({ fetchJson: async (url) => { if (url === "mock://manifest") return two; if (url === "mock://movilidad") return source; throw new Error("temporary partial failure"); } });
  const result = await runGroqWorkflow({ pregunta: question }); assert.ok(result.busqueda.length > 0);
});

test("A5-A6 error total de manifiesto no usa fallback fijo", async () => {
  now += 10_000; configureCorpus(oneSourceManifest, source); await runGroqWorkflow({ pregunta: question });
  const before = requests.length;
  updateWorkflowTestDependencies({ fetchJson: async (url) => { if (url === "mock://manifest") throw new Error("manifest unavailable"); return source; } });
  const result = await runGroqWorkflow({ pregunta: question }); assert.ok(result.articulos.length > 0); assert.equal(requests.length, before);
});

test("A7 el proveedor documental puede recuperarse tras un fallo temporal", async () => {
  now += 10_000; configureCorpus(oneSourceManifest, source); await runGroqWorkflow({ pregunta: question });
  updateWorkflowTestDependencies({ fetchJson: async (url) => { if (url === "mock://manifest") throw new Error("temporary outage"); return source; } }); await runGroqWorkflow({ pregunta: question });
  updateWorkflowTestDependencies({ fetchJson: async (url) => url === "mock://manifest" ? oneSourceManifest : source }); const result = await runGroqWorkflow({ pregunta: question });
  assert.equal(result.dominio, "coberturas"); assert.ok(result.articulos.length > 0);
});

test("A8 solicitudes concurrentes comparten carga documental", async () => {
  now += 10_000; let releases!: () => void; const gate = new Promise<void>((resolve) => { releases = resolve; });
  configureCorpus(oneSourceManifest, source, { delay: () => gate });
  const first = runGroqWorkflow({ pregunta: question }); const second = runGroqWorkflow({ pregunta: question });
  releases(); const results = await Promise.all([first, second]); assert.ok(results.every((result) => result.articulos.length > 0));
});

async function queryNomencladores(pregunta: string, generalData: unknown = generalList, centersData: unknown = centersList) {
  now += 6 * 60_000;
  const sources = [
    { id: "nomenclador_docente_catamarca", dominio: "general", referencia: "Decreto Acuerdo 2431/2016", url: "mock://general", activo: true },
    { id: "nomenclador_centros_educativos", dominio: "general", referencia: "Decreto ECyT 2453/2019, Artículo 2", url: "mock://centros", activo: true },
    { id: "nomenclador_jardines_maternales", dominio: "general", referencia: "Decreto ECyT 1480/2019", url: "mock://jardines", activo: true },
  ];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "1.9.0", fuentes: sources } : url === "mock://general" ? generalData : url === "mock://centros" ? centersData : gardensList, groqClient: mockClient });
  return runGroqWorkflow({ pregunta });
}

test("Caso 9: pipeline recupera escuela común del Decreto 2431/2016", async () => {
  const before = requests.length;
  const result = await queryNomencladores("Maestro de Grado Jornada Extendida de escuela común, nomenclador 2431/2016");
  assert.equal(requests.length, before); assert.match(result.respuesta, /Maestro de Grado Jornada Extendida/); assert.match(result.respuesta, /35/); assert.match(result.respuesta, /Decreto Acuerdo 2431\/2016/);
  assert.doesNotMatch(result.respuesta, /CAT2453-CE|Jardín Maternal/); assert.equal(result.dominio, "nomenclador");
});

test("v3: maestro de grado de jornada completa usa el registro general de escuela común", async () => {
  const before = requests.length;
  const result = await queryNomencladores("¿Cuántas horas reloj semanales y puntos de incompatibilidad tiene un maestro de grado de jornada completa de una escuela común?");
  assert.equal(requests.length, before); assert.ok(result.referencias.some((reference: string) => /CAT2431-052/.test(reference))); assert.match(result.respuesta, /Jornada: Completa/);
  assert.match(result.respuesta, /Horas reloj semanales: 40/); assert.match(result.respuesta, /Puntos de incompatibilidad: 36/);
  assert.match(result.respuesta, /Nivel Primario Común/); assert.doesNotMatch(result.respuesta, /CAT2453-CE|CAT-1480/);
});

test("Caso 10: contexto operativo incluye Centros Educativos 2453/2019", async () => {
  await queryNomencladores("Director General de Centros Educativos Decreto 2453/2019");
  const userMessage = requests.at(-1).messages[1].content;
  assert.match(userMessage, /CAT2453-CE-001/); assert.match(userMessage, /Artículo 2/); assert.match(userMessage, /Centros Educativos/);
});

test("Caso 11: pipeline recupera la categoría de Jardines Pasitos Cuidados", async () => {
  await queryNomencladores("Director de Jardín Maternal Pasitos Cuidados Decreto 1480/2019");
  const userMessage = requests.at(-1).messages[1].content;
  assert.match(userMessage, /CAT-1480-2019-09/); assert.match(userMessage, /Director\/a de Jardín Maternal/); assert.match(userMessage, /Decreto ECyT N.º 1480\/2019/);
});

test("Caso 12: prompt identifica horas, incompatibilidad y puntos del director maternal por separado", async () => {
  const before = requests.length;
  const result = await queryNomencladores("¿Cuántas horas reloj semanales, puntos de incompatibilidad y puntos salariales tiene un director de Jardín Maternal Pasitos Cuidados?");
  assert.equal(requests.length, before); assert.match(result.respuesta, /Horas reloj semanales: 30/); assert.match(result.respuesta, /Puntos de incompatibilidad: 30/); assert.match(result.respuesta, /Puntos salariales\/nomenclador: 436/);
});

test("Caso 13: preceptor usa registro general de Centros, sin mezclar POF", async () => {
  const before = requests.length;
  const result = await queryNomencladores("¿Cuántas horas reloj semanales y puntos de incompatibilidad tiene un preceptor de Centros Educativos?");
  assert.equal(requests.length, before); assert.ok(result.referencias.some((reference: string) => /CAT2453-CE-015/.test(reference))); assert.match(result.respuesta, /Horas reloj semanales: 30/); assert.match(result.respuesta, /Puntos de incompatibilidad: 18/); assert.match(result.respuesta, /Norma: .*Artículo 2/); assert.doesNotMatch(result.respuesta, /POF específica/);
});

test("Caso 14: comparación recupera y mantiene identidad de ambas instituciones", async () => {
  const before = requests.length;
  const result = await queryNomencladores("¿Qué diferencias existen entre un director de Centro Educativo y un director de Jardín Maternal Pasitos Cuidados?");
  assert.equal(requests.length, before); assert.ok(result.referencias.some((reference: string) => /CAT2453-CE-001/.test(reference))); assert.ok(result.referencias.some((reference: string) => /CAT-1480-2019-09/.test(reference))); assert.match(result.respuesta, /Decreto ECyT 2453\/2019/); assert.match(result.respuesta, /Decreto ECyT N.º 1480\/2019/);
});

async function queryIntegrity(pregunta: string, id: string, dominio: string, data: unknown) {
  now += 6 * 60_000;
  const url = `mock://${id}`;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (requested) => requested === "mock://manifest"
    ? { version: "test", fuentes: [{ id, dominio, referencia: id === "ley_26206_educacion_nacional" ? "Ley Nacional 26.206" : id === "decreto_ley_3387_educacion_privada" ? "Decreto-Ley 3387" : id === "coberturas_decreto_636" ? "Decreto Acuerdo 636/2021 y Resolución RESRH-2021-3335-E-CAT-MTRH" : "Ley Provincial 5381 Catamarca", url, activo: true }] }
    : data, groqClient: mockClient });
  const before = requests.length;
  const result = await runGroqWorkflow({ pregunta });
  return { result, prompt: requests.length > before ? requests.at(-1).messages[1].content : "", generated: requests.length > before };
}

test("Caso 15: artículo derogado se responde como histórico y no vigente", async () => {
  const { result } = await queryIntegrity("Ley 26.206 artículo 9", "ley_26206_educacion_nacional", "general", nationalLaw);
  assert.match(result.respuesta, /histórico/); assert.match(result.respuesta, /derogado/); assert.match(result.respuesta, /Ley 27.798/); assert.doesNotMatch(result.respuesta, /no será inferior al seis por ciento.*vigente/i);
});

test("Caso 16: sustitución del artículo 16 prioriza resumen no literal", async () => {
  const { result } = await queryIntegrity("Ley 26.206 artículo 16", "ley_26206_educacion_nacional", "general", nationalLaw);
  assert.match(result.respuesta, /sustituido/); assert.match(result.respuesta, /Ley 27.045/); assert.match(result.respuesta, /resumen.*no una transcripción oficial/i); assert.match(result.respuesta, /cuatro años/); assert.doesNotMatch(result.respuesta, /desde la edad de cinco años como vigente/i);
});

test("Caso 17: artículo 92 conserva modificación y resumen en prompt Groq", async () => {
  const { prompt, generated } = await queryIntegrity("Ley 26.206 artículo 92", "ley_26206_educacion_nacional", "general", nationalLaw);
  assert.equal(generated, true); assert.match(prompt, /Artículo 92/); assert.match(prompt, /Ley 27\.621, art\. 25/); assert.match(prompt, /resumen_no_literal/); assert.match(prompt, /conciencia ambiental/); assert.match(prompt, /histórico/);
});

test("Caso 18: artículo 50 ausente informa incompletitud y no inventa texto", async () => {
  const { result, generated } = await queryIntegrity("Decreto-Ley 3387 artículo 50", "decreto_ley_3387_educacion_privada", "general", privateLaw);
  assert.equal(generated, false); assert.match(result.respuesta, /no está disponible/); assert.match(result.respuesta, /33 a 75 están ausentes/); assert.match(result.respuesta, /no deben completarse por inferencia/); assert.equal(result.articulos.some((item) => String(item.articulo).includes("50")), false);
});

test("Caso 19: artículo 32 truncado entrega advertencia editorial por separado", async () => {
  const { result, generated } = await queryIntegrity("Decreto-Ley 3387 artículo 32", "decreto_ley_3387_educacion_privada", "general", privateLaw);
  assert.equal(generated, false); assert.match(result.respuesta, /está truncado/); assert.match(result.respuesta, /no es íntegro/); assert.match(result.respuesta, /no puedo reconstruir/); assert.match(JSON.stringify(result.articulos), /control_documental/);
});

test("auditoría final: comparación no presenta un artículo derogado como vigente", async () => {
  const { result, generated } = await queryIntegrity("Compará los artículos 8 y 9 de la Ley Nacional 26.206 según su vigencia", "ley_26206_educacion_nacional", "general", nationalLaw);
  assert.equal(generated, false); assert.match(result.respuesta, /incluye artículos que la fuente marca como no vigentes/i);
  assert.match(result.respuesta, /Artículo 9: figura como derogado/); assert.doesNotMatch(result.respuesta, /seis por ciento.*vigente/i);
});

test("auditoría final: artículo truncado bloquea una comparación como si ambos textos fueran completos", async () => {
  const { result, generated } = await queryIntegrity("Compará los artículos 31 y 32 del Decreto-Ley 3387", "decreto_ley_3387_educacion_privada", "general", privateLaw);
  assert.equal(generated, false); assert.match(result.respuesta, /artículo 32 está truncado/i); assert.match(result.respuesta, /no puedo reconstruir/);
  assert.doesNotMatch(result.respuesta, /presentaré.*como vigente/i);
});

test("Caso 20: Ley 5381 marca vigencia no verificada en contexto Groq", async () => {
  const { prompt, generated } = await queryIntegrity("Ley Provincial 5381 Catamarca artículo 49", "ley_5381_educacion_catamarca", "general", provincialLaw);
  assert.equal(generated, true); assert.match(prompt, /Ley Provincial 5381 Catamarca/); assert.match(prompt, /Jurisdicción: Catamarca/); assert.match(prompt, /vigencia y modificaciones posteriores no verificadas/);
});

test("Caso 21: Decreto 636 y Resolución 3335 conservan anexo reemplazado", async () => {
  const previousAnswer = mockAnswer;
  mockAnswer = "La Ley Nacional 26.206, artículo 2, dispone una regla distinta.";
  const { result, prompt, generated } = await queryIntegrity("¿Qué anexo del Decreto Acuerdo 636/2021 modifica la Resolución RESRH-2021-3335-E-CAT-MTRH?", "coberturas_decreto_636", "coberturas", coberturas636);
  mockAnswer = previousAnswer;
  assert.equal(generated, true); assert.match(prompt, /Dcto\. Acdo\. N° 636\/2021/); assert.match(prompt, /RESRH-2021-3335/); assert.match(prompt, /como Anexo II/); assert.match(prompt, /Educación Secundaria en todas sus Modalidades/); assert.match(prompt, /será reemplazado por el presente Anexo II/);
  assert.equal(result.origen, "local_rag_fallback"); assert.doesNotMatch(result.respuesta, /Ley Nacional 26\.206/);
});

test("Caso 22: comparación recupera Ley 26058 nacional y Ley 5381 provincial", async () => {
  const data = { v: ley26058, p: provincialLaw };
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version:"test", fuentes:[
    {id:"ley_26058_educacion_tecnico_profesional",dominio:"general",referencia:"Ley Nacional 26.058",url:"mock://26058",activo:true},
    {id:"ley_5381_educacion_catamarca",dominio:"general",referencia:"Ley Provincial 5381 Catamarca",url:"mock://5381",activo:true},
  ]} : url === "mock://26058" ? data.v : data.p, groqClient:mockClient });
  const before=requests.length; await runGroqWorkflow({pregunta:"¿Qué diferencias existen entre la Ley Nacional 26.058 de Educación Técnico Profesional y la Ley Provincial 5381 de Educación de Catamarca respecto de la educación secundaria técnica?"});
  const prompt=requests[before].messages[1].content; assert.match(prompt,/Ley Nacional 26\.058/); assert.match(prompt,/Ley Provincial 5381/);
  const blocks=prompt.split(/### Fragmento \d+/).slice(1); const national=blocks.filter((block:string)=>block.includes("Norma identificada: Ley 26.058")).join("\n"); const catamarca=blocks.filter((block:string)=>block.includes("Norma identificada: Ley 5381")).join("\n");
  assert.ok(national); assert.ok(catamarca); assert.match(national,/Artículo\/s: Artículo \d+/); assert.match(national,/Jurisdicción: Nacional/); assert.match(catamarca,/Artículo\/s: Artículo \d+/); assert.match(catamarca,/Jurisdicción: Catamarca/); assert.match(prompt,/vigencia y modificaciones posteriores no verificadas/);
  assert.match(national,/Artículo\/s: Artículo 22/); assert.match(catamarca,/Artículo\/s: Artículo 54/); assert.match(catamarca,/Artículo\/s: Artículo 35/);
  const nationalArticles=new Set(Array.from(national.matchAll(/Artículo\/s: Artículo (\d+)/g),match=>match[1]));
  const crossNormArticle=Array.from(catamarca.matchAll(/Artículo\/s: Artículo (\d+)/g),match=>match[1]).find(article=>!nationalArticles.has(article)); assert.ok(crossNormArticle,"se necesita un artículo recuperado solo de la norma provincial");
  mockAnswer=`La Ley Nacional 26.058, artículo ${crossNormArticle}, establece esa misma regla.`;
  setWorkflowTestDependencies({now:()=>now,fetchJson:async(url)=>url==="mock://manifest"?{version:"test",fuentes:[
    {id:"ley_26058_educacion_tecnico_profesional",dominio:"general",referencia:"Ley Nacional 26.058",url:"mock://26058",activo:true},
    {id:"ley_5381_educacion_catamarca",dominio:"general",referencia:"Ley Provincial 5381 Catamarca",url:"mock://5381",activo:true},
  ]}:url==="mock://26058"?data.v:data.p,groqClient:mockClient});
  const invalidCitation=await runGroqWorkflow({pregunta:"¿Qué diferencias existen entre la Ley Nacional 26.058 de Educación Técnico Profesional y la Ley Provincial 5381 de Educación de Catamarca respecto de la educación secundaria técnica?"});
  assert.equal(invalidCitation.origen,"local_rag_fallback"); mockAnswer="El artículo 6 establece el cambio automático de suplente a interino.";
});

test("regresión: consulta temática de artículo resuelve el régimen de licencias sin pedir norma", async () => {
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest"
    ? { version:"theme", fuentes:[{id:"licencias_docentes_provincial",dominio:"licencias",referencia:"Régimen Provincial de Licencias Docentes",url:"mock://licenses",activo:true}] }
    : licenciaRegression, groqClient:mockClient });
  const before = requests.length;
  const result = await runGroqWorkflow({ pregunta:"¿Qué establece el artículo 16 del régimen de licencias docentes?" });
  assert.equal(requests.length, before); assert.notEqual(result.tipo, "aclaracion"); assert.equal(result.origen, "local_rag");
  assert.match(result.respuesta, /ART[IÍ]CULO 16/); assert.match(result.respuesta, /veinticinco \(25\) días corridos/);
});

test("regresión: advertencia del artículo 32 no bloquea artículo completo del Decreto-Ley 3387", async () => {
  const previousAnswer = mockAnswer; mockAnswer = "El fragmento consultado está disponible en la fuente documental.";
  const { result, prompt, generated } = await queryIntegrity("Decreto-Ley 3387 artículo 1", "decreto_ley_3387_educacion_privada", "general", privateLaw);
  mockAnswer = previousAnswer;
  assert.equal(generated, true); assert.match(prompt, /Artículo 1/); assert.doesNotMatch(result.respuesta, /está truncado/);
});

test("regresión: artículo derogado de otra sección no interrumpe artículo vigente consultado", async () => {
  const previousAnswer = mockAnswer; mockAnswer = "El artículo consultado establece que la educación es un derecho personal y social.";
  const { result, prompt, generated } = await queryIntegrity("Ley Nacional 26.206 artículo 2", "ley_26206_educacion_nacional", "general", nationalLaw);
  mockAnswer = previousAnswer;
  assert.equal(generated, true); assert.match(prompt, /Artículo 2/); assert.doesNotMatch(result.respuesta, /texto histórico|derogado|sustituido/i);
});

test("regresión: acepta ambos órdenes de cita al validar identidad normativa y artículo", async () => {
  const previousAnswer = mockAnswer; mockAnswer = "La Ley 3122, artículo 6, reconoce derechos; también, el artículo 6 de la Ley Provincial 3122 trata esos derechos.";
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest"
    ? { version:"citations", fuentes:[{id:"estatuto_docente_provincial",dominio:"estatuto",referencia:"Ley Provincial 3122 Catamarca",url:"mock://estatuto",activo:true}] }
    : estatutoRegression, groqClient:mockClient });
  const result = await runGroqWorkflow({ pregunta:"Ley Provincial 3122 artículo 6", dominio:"estatuto" }); mockAnswer = previousAnswer;
  assert.equal(result.origen, "groq_rag"); assert.match(result.respuesta, /Ley 3122, artículo 6/); assert.match(result.respuesta, /artículo 6 de la Ley Provincial 3122/);
});

test("regresión: rechazo de cita cuyo número solo comparte una subcadena", async () => {
  const previousAnswer = mockAnswer; mockAnswer = "La Ley Provincial 31220, artículo 6, establece esta regla.";
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest"
    ? { version:"citation-mismatch", fuentes:[{id:"estatuto_docente_provincial",dominio:"estatuto",referencia:"Ley Provincial 3122 Catamarca",url:"mock://estatuto",activo:true}] }
    : estatutoRegression, groqClient:mockClient });
  const result = await runGroqWorkflow({ pregunta:"Ley Provincial 3122 artículo 6", dominio:"estatuto" }); mockAnswer = previousAnswer;
  assert.equal(result.origen, "local_rag_fallback"); assert.doesNotMatch(result.respuesta, /31220/);
});

test("regresión: mismo corpus recargado después del TTL conserva la respuesta cacheada", async () => {
  const previousAnswer = mockAnswer; mockAnswer = "Respuesta estable del corpus de prueba.";
  const stableManifest = { version:"cache-stable", fuentes:[{id:"movilidad_docente_decreto_533",dominio:"coberturas",referencia:"Decreto Acuerdo 533/2021 Catamarca",url:"mock://movilidad",activo:true}] };
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? stableManifest : source, groqClient:mockClient });
  const questionStable = "Decreto 533/2021 artículo 6, consulta estable de prueba";
  await runGroqWorkflow({ pregunta:questionStable }); const generatedAtFirst = requests.length;
  now += 6 * 60_000;
  updateWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? stableManifest : structuredClone(source) });
  const response = await runGroqWorkflow({ pregunta:questionStable }); mockAnswer = previousAnswer;
  assert.equal(requests.length, generatedAtFirst); assert.match(response.respuesta, /Respuesta estable/);
});

test("regresión: Ley 5381 activa se asigna al dominio educacion_provincial por su ID", async () => {
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest"
    ? { version:"law5381", fuentes:[{id:"ley_5381_educacion_catamarca",dominio:"general",referencia:"Ley Provincial 5381 Catamarca",url:"mock://5381",activo:true}] }
    : provincialLaw, groqClient:mockClient });
  const result = await runGroqWorkflow({ pregunta:"Ley Provincial 5381 Catamarca artículo 49", dominio:"educacion_provincial" });
  assert.equal(result.dominio, "educacion_provincial"); assert.ok(result.articulos.length > 0);
});

test("regresión: comparación multinormativa no usa Ley 5381 para la referencia parcial 381", async () => {
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest"
    ? { version:"exact-multinorm", fuentes:[{id:"ley_5381_educacion_catamarca",dominio:"general",referencia:"Ley Provincial 5381 Catamarca",url:"mock://5381",activo:true}] }
    : provincialLaw, groqClient:mockClient });
  const before = requests.length;
  const result = await runGroqWorkflow({ pregunta:"¿Qué diferencias existen entre la Ley Provincial 5381 y la Ley Provincial 381?", dominio:"educacion_provincial" });
  assert.equal(requests.length, before); assert.match(result.respuesta, /Ley provincial 381: no está incorporada al manifiesto/i);
  assert.doesNotMatch(result.respuesta, /Norma identificada: Ley 381\b/);
});

test("Caso 23: artículo sin norma ni contexto solicita aclaración sin retrieval", async () => {
  const before=downloads; const beforeRequests=requests.length; const result=await runGroqWorkflow({pregunta:"¿Qué establece el artículo 35?"});
  assert.equal(result.tipo,"aclaracion"); assert.match(result.respuesta,/¿De qué norma/); assert.equal(downloads,before); assert.equal(requests.length,beforeRequests);
});

test("Caso 24: contexto por solicitud resuelve seguimiento y nueva norma prevalece", async () => {
  const manifestValue={version:"test",fuentes:[
    {id:"movilidad_docente_decreto_533",dominio:"coberturas",referencia:"Decreto Acuerdo 533/2021 Catamarca",url:"mock://mob",activo:true},
    {id:"ley_26058_educacion_tecnico_profesional",dominio:"general",referencia:"Ley Nacional 26.058",url:"mock://law",activo:true},
  ]};
  now+=6*60_000; setWorkflowTestDependencies({now:()=>now,fetchJson:async(url)=>url==="mock://manifest"?manifestValue:url==="mock://mob"?source:ley26058,groqClient:mockClient});
  const first=await runGroqWorkflow({pregunta:"¿Qué establece el Decreto Acuerdo 533/2021 sobre la movilidad docente?"});
  const before=requests.length; const follow=await runGroqWorkflow({pregunta:"¿Y qué establece el artículo 6?",contextoConversacional:"Decreto Acuerdo 533/2021, movilidad docente"});
  assert.equal(follow.dominio,"coberturas"); assert.ok(follow.articulos.some((a)=>String(a.articulo).includes("6"))); assert.equal(requests.length,before); assert.equal(follow.origen,"local_rag");
  assert.ok(follow.referencias.some((reference)=>/533\/2021/.test(reference)));
  assert.match(follow.respuesta,/primer docente suplente/i); assert.match(follow.respuesta,/baja del interino o titular suplido/i);
  assert.doesNotMatch(follow.respuesta,/artículo 5|trámite adicional|requisito no documentado/i);
  const switched=await runGroqWorkflow({pregunta:"¿Y el artículo 6 de la Ley 26.058?",contextoConversacional:"Decreto Acuerdo 533/2021"});
  assert.equal(switched.dominio,"educacion_tecnico_profesional"); assert.ok(switched.referencias.some((r)=>r.includes("26.058"))); assert.notEqual(first.dominio,switched.dominio);
});

test("Caso 25: fuentes inactivas del manifiesto v1.9 no se descargan ni llegan a Groq", async () => {
  const productionManifest=JSON.parse(await readFile(new URL("./fixtures/manifest.json",import.meta.url),"utf8"));
  const inactiveUrls=productionManifest.fuentes.filter((f:any)=>f.activo===false).map((f:any)=>f.url);
  const fetched:string[]=[]; now+=6*60_000;
  setWorkflowTestDependencies({now:()=>now,fetchJson:async(url)=>{fetched.push(url); if(url==="mock://manifest")return productionManifest; if(url.includes("decreto_533_2021"))return source; if(url.includes("decreto_636"))return coberturas636; return [];},groqClient:mockClient});
  for(const pregunta of ["¿Qué establece la Ley Nacional 26.206?","¿Qué establece el artículo 35 de la Ley Provincial 5381?","¿Qué derechos reconoce el Decreto-Ley 3387 a los docentes de gestión privada?","¿Cómo funciona un sumario según el Decreto 413/2000?"]){
    const before=requests.length; const result=await runGroqWorkflow({pregunta}); assert.match(result.respuesta,/fuente está inactiva/i); assert.equal(requests.length,before);
  }
  const unknown=await runGroqWorkflow({pregunta:"¿Qué establece la Ley Nacional 9999?"}); assert.doesNotMatch(unknown.respuesta,/fuente está inactiva/i); assert.match(unknown.respuesta,/Ley Nacional 9999: no está incorporada al manifiesto/i);
  assert.ok(inactiveUrls.every((url:string)=>!fetched.includes(url)));
});

async function runWithSources(pregunta: string, fuentes: any[], payloads: Record<string, unknown>, answer: string, dominio?: string) {
  now += 6 * 60_000;
  const fetched: string[] = [];
  const before = requests.length;
  const previousAnswer = mockAnswer;
  mockAnswer = answer;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => {
    fetched.push(url);
    if (url === "mock://manifest") return { version: "regresion-v1", fuentes };
    if (url in payloads) return payloads[url];
    throw new Error(`unexpected URL ${url}`);
  }, groqClient: mockClient });
  try {
    const result = await runGroqWorkflow({ pregunta, ...(dominio ? { dominio: dominio as any } : {}) });
    const prompt = requests.length > before ? requests.at(-1).messages[1].content : "";
    return { result, prompt, fetched, generated: requests.length > before };
  } finally {
    mockAnswer = previousAnswer;
  }
}

test("regresión focalizada: variantes inequívocas de Decreto-Ley 3387 recuperan el artículo 38", async () => {
  const decreeLawArticle38 = [{
    id: "LEY3387-ART-038", tipo: "articulo", articulo: "Artículo 38", numero_articulo: 38,
    contenido: "ARTICULO 38.- Será Organismo del Gobierno Escolar la Dirección General de la Enseñanza Privada para todo nivel pre-primario y primario que dependerá del Consejo General de Educación de la Provincia.",
    documento: "Decreto-Ley 3387/1978", norma_original: "Decreto-Ley 3387/1978", dominio: "educacion_privada",
    jurisdiccion: "Catamarca", estado_vigencia: "Texto actualizado según Ley 4357; vigencia posterior no verificada.",
  }];
  const sources = [{ id: "decreto_ley_3387_educacion_privada", dominio: "educacion_privada", referencia: "Decreto-Ley 3387/1978", url: "mock://decreto-ley-3387-real", activo: true }];
  const payloads = { "mock://decreto-ley-3387-real": decreeLawArticle38 };
  const variants = [
    "¿Qué establece el artículo 38 del Decreto-Ley 3387/1978?",
    "¿Qué establece el artículo 38 del Decreto Ley 3387/1978?",
    "¿Qué establece el artículo 38 del Decreto ley 3387 barra 1978?",
  ];
  for (const question of variants) {
    const outcome = await runWithSources(question, sources, payloads,
      "El artículo 38 del Decreto-Ley 3387/1978 dispone que la Dirección General de la Enseñanza Privada es organismo del Gobierno Escolar.");
    assert.equal(outcome.result.dominio, "educacion_privada");
    assert.ok(outcome.result.articulos.some((item: any) => String(item.articulo).includes("38")));
    assert.match(JSON.stringify(outcome.result), /Decreto-Ley 3387\/1978/);
    assert.match(JSON.stringify(outcome.result), /Será Organismo del Gobierno Escolar/);
  }
});

test("regresión focalizada: cursos aprobados se resuelven como servicio con o sin dominio general", async () => {
  const sources = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Servicios institucionales de la App SiDCa", url: "mock://approved-courses", activo: true }];
  const payloads = { "mock://approved-courses": serviciosSidca };
  const scenarios = [
    { question: "¿Dónde puedo consultar mis cursos aprobados?" },
    { question: "¿Dónde veo mis cursos aprobados?", dominio: "general" },
    { question: "¿Cómo consulto las capacitaciones que aprobé?" },
    { question: "¿Dónde puedo consultar mis cursos aprobados en la App SIDCA?", dominio: "general" },
  ];
  for (const scenario of scenarios) {
    const before = requests.length;
    const outcome = await runWithSources(scenario.question, sources, payloads, "no debe llamarse a Groq", scenario.dominio);
    assert.equal(outcome.result.dominio, "servicios", scenario.question);
    assert.equal(outcome.generated, false, scenario.question);
    assert.equal(requests.length, before, scenario.question);
    assert.match(outcome.result.respuesta, /Información\s*>\s*Capacitaciones\s*>\s*Cursos Aprobados/i);
    assert.ok(outcome.result.referencias.some((reference: string) => /Capacitaciones/i.test(reference)));
  }
});

test("regresión focalizada: certificados de capacitación usan servicio, licencia por curso o examen sigue en licencias", async () => {
  const serviceSources = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Servicios institucionales de la App SiDCa", url: "mock://training-certificates", activo: true }];
  const serviceOutcome = await runWithSources("¿Dónde están mis certificados de capacitación?", serviceSources,
    { "mock://training-certificates": servicesCertificatesUpdated }, "no debe llamarse a Groq", "general");
  assert.equal(serviceOutcome.result.dominio, "servicios");
  assert.equal(serviceOutcome.generated, false);
  assert.match(serviceOutcome.result.respuesta, /Información\s*>\s*Capacitaciones\s*>\s*Cursos Aprobados/i);

  const licenseSources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015 – Régimen de Licencias Docentes", url: "mock://training-licenses", activo: true }];
  for (const question of ["¿Qué licencia corresponde por capacitación con auspicio oficial?", "¿Qué licencia corresponde para rendir un examen?"]) {
    const outcome = await runWithSources(question, licenseSources, { "mock://training-licenses": licenciaRegression }, "La consulta corresponde al régimen de licencias.", "general");
    assert.equal(outcome.result.dominio, "licencias", question);
  }
});

test("regresión focalizada: Decreto 413/2000 artículo 25 funciona y artículo 84 no se reincorpora", async () => {
  const sumariosArticle25 = [{
    id: "DEC413-ANEXO-ART-025", tipo: "articulo", articulo: "25", numero_articulo: 25,
    contenido: "ARTÍCULO 25° (Texto según Dcto. T.R. y H. N° 682/21, art. 2°): De la inhibición y recusación: El Director Provincial de Sumarios Docentes, el Instructor Sumariantes y el Secretario Actuante podrán INHIBIRSE o ser RECUSADOS con expresión de causa. La inhibición espontánea de los funcionarios actuantes, deberá efectuarse inmediatamente al tomar conocimiento de la causal de inhibición. En el supuesto que la inhibición o recusación recaiga sobre el Director Provincial de Sumarios Docentes, lo subrogará otro funcionario de igual rango o superior al mismo, designado por Resolución del Ministerio de Trabajo y Recursos Humanos.",
    documento: "Decreto 413/2000", norma_original: "Decreto 413/2000", componente_normativo: "Anexo del Reglamento de Sumarios",
    dominio: "sumarios", jurisdiccion: "Provincial — Catamarca",
  }];
  const sources = [{ id: "sumarios_decreto_413_2000", dominio: "sumarios", referencia: "Decreto 413/2000 — Reglamento de Sumarios", url: "mock://sumarios-413", activo: true }];
  const payloads = { "mock://sumarios-413": sumariosArticle25 };
  const article25 = await runWithSources("¿Qué establece el artículo 25 del Reglamento de Sumarios del Decreto 413/2000?", sources, payloads,
    "El artículo 25 regula la inhibición y recusación de las autoridades sumariales.");
  assert.equal(article25.result.dominio, "sumarios");
  assert.ok(article25.result.articulos.some((item: any) => String(item.articulo).includes("25")));
  assert.match(JSON.stringify(article25.result.articulos), /INHIBIRSE o ser RECUSADOS/);
  const article84 = await runWithSources("¿Qué establece el artículo 84 del Reglamento de Sumarios del Decreto 413/2000?", sources, payloads,
    "no debe llamarse a Groq");
  assert.equal(article84.generated, false);
  assert.match(article84.result.respuesta, /no contiene el\/los artículo\/s solicitado\/s: 84/);
  assert.equal(article84.result.articulos.some((item: any) => String(item.articulo).includes("84")), false);
});

async function runWithStructuredV111(pregunta: string, options: {
  includeDocente?: boolean;
  includePaternity?: boolean;
  docente?: unknown;
  paternity?: unknown;
  answer?: string;
} = {}) {
  now += 6 * 60_000;
  const sources = manifestV111Real.fuentes.filter((source: any) =>
    (source.id === "licencias_docentes_provincial" && options.includeDocente !== false)
    || (source.id === "licencias_generales_decreto_1875_1994_modificado_153_2019" && options.includePaternity !== false))
    .map((source: any) => ({ ...source, url: source.id === "licencias_docentes_provincial" ? "mock://regimen-v111" : "mock://paternidad-v111" }));
  const manifestV111 = { ...manifestV111Real, fuentes: sources };
  const payloads: Record<string, unknown> = {
    "mock://regimen-v111": options.docente ?? licenseV111Real,
    "mock://paternidad-v111": options.paternity ?? paternityV111Real,
  };
  const fetched: string[] = [];
  const before = requests.length;
  const previousAnswer = mockAnswer;
  mockAnswer = options.answer ?? "La documentación no permite confirmar una comparación estructurada completa.";
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => {
    fetched.push(url);
    if (url === "mock://manifest") return manifestV111;
    if (url in payloads) return payloads[url];
    throw new Error(`unexpected URL ${url}`);
  }, groqClient: mockClient });
  try {
    const result = await runGroqWorkflow({ pregunta, dominio: "licencias" });
    const prompt = requests.length > before ? requests.at(-1).messages[1].content : "";
    return { result, groqCalls: requests.length - before, fetched, prompt };
  } finally { mockAnswer = previousAnswer; }
}

async function runWithCurrentManifest(pregunta: string, documentsBySourceId: Record<string, unknown>, answer: string,
  failSourceIds: string[] = []) {
  now += 6 * 60_000;
  const before = requests.length;
  const previousAnswer = mockAnswer;
  mockAnswer = answer;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => {
    if (url === "mock://manifest") return manifestV110;
    const source = manifestV110.fuentes.find((item: any) => item.url === url);
    if (!source) throw new Error(`unexpected source URL ${url}`);
    if (failSourceIds.includes(source.id)) throw new Error(`temporary failure for ${source.id}`);
    return documentsBySourceId[source.id] ?? [];
  }, groqClient: mockClient });
  try {
    const result = await runGroqWorkflow({ pregunta });
    const prompt = requests.length > before ? requests.at(-1).messages[1].content : "";
    return { result, prompt, generated: requests.length > before };
  } finally { mockAnswer = previousAnswer; }
}

test("v3.2: las diez preguntas completas del DOCX atraviesan el flujo sin codificar la clave", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-evaluacion-real", activo: true }];
  const documentos = [...licenciaRegression, ...licenseEvaluationReal, ...licenseParticularsReal];
  const targets = new Map<number, string>([[1, "20"], [2, "30"], [3, "41"], [4, "35"], [5, "49"], [6, "45"], [7, "50"], [8, "48"], [10, "26"]]);

  for (const item of examQuestions) {
    const before = requests.length;
    const result = await runWithSources(item.question, fuentes, { "mock://licencias-evaluacion-real": documentos }, "Respuesta simulada basada en los fragmentos documentales.");
    if (item.id === 9) {
      assert.equal(result.generated, false, item.question);
      assert.equal(requests.length, before);
      assert.match(result.result.respuesta, /Decreto Acuerdo 1875\/1994.*no está incorporada al manifiesto/i);
      assert.doesNotMatch(result.result.respuesta, /10 días hábiles|se aplica a docentes/i);
      continue;
    }
    const article = targets.get(item.id)!;
    assert.equal(result.result.dominio, "licencias", item.question);
    if (item.id === 7 || item.id === 10) {
      assert.equal(result.generated, false, item.question);
      assert.ok(result.result.articulos.some((record: any) => String(record.articulo) === article));
    } else {
      assert.equal(result.generated, true, item.question);
      assert.match(result.prompt, new RegExp(`Artículo/s: ${article}`), item.question);
      assert.match(result.prompt, /A\./, item.question);
      assert.ok(result.result.articulos.some((record: any) => String(record.articulo) === article), item.question);
      if (item.id === 6) {
        assert.match(result.prompt, /Seleccione las TRES opciones correctas/);
        assert.match(result.prompt, /E\. Un profesor de Secundaria/);
        assert.doesNotMatch(result.prompt, /PARA ACOMPAÑAR AL CÓNYUGE\/CONCUBINO/);
      }
    }
  }
});

test("v3.2: alternativas operativas aceptan distintos marcadores y disposiciones sin perder la intención principal", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://opciones-formatos", activo: true }];
  const options = [
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción. A) Artículo 30° B) Artículo 41° C) Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción. A. Artículo 30° B. Artículo 41° C. Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción. A: Artículo 30° B: Artículo 41° C: Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción. A- Artículo 30° B- Artículo 41° C- Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción. (A) Artículo 30° (B) Artículo 41° (C) Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción.\nA) Artículo 30°\nB) Artículo 41°\nC) Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción.\n\nA) Artículo 30°\n\nB) Artículo 41°\n\nC) Artículo 45°",
    "¿Qué artículo corresponde para una capacitación docente con auspicio oficial? Seleccione una opción. C) Artículo 45° A) Artículo 30° B) Artículo 41°",
  ];
  for (const question of options) {
    const outcome = await runWithSources(question, sources, { "mock://opciones-formatos": licenseEvaluationReal }, "La capacitación oficial se encuentra regulada en el artículo 41.");
    assert.equal(outcome.result.dominio, "licencias", question);
    assert.equal(outcome.generated, true, question);
    assert.match(outcome.prompt, /Artículo\/s: 41/, question);
    assert.match(outcome.prompt, /Artículo 41°/, question);
  }
  const incisos = await runWithSources("¿Qué establece el artículo 20 incisos a) y b) sobre licencia por largo tratamiento?", sources,
    { "mock://opciones-formatos": [...licenciaRegression, ...licenseEvaluationReal] }, "Respuesta sobre incisos documentados.");
  assert.equal(incisos.generated, true); assert.match(incisos.prompt, /Artículo\/s: 20/);
  assert.doesNotMatch(incisos.prompt, /A\. Artículo 30/);
});

test("v3.2: donación de sangre con opciones en un párrafo conserva artículo y límites documentales", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://donacion-opciones", activo: true }];
  const outcome = await runWithSources("¿Qué artículo contempla la donación de sangre durante la jornada laboral? A) Artículo 49° B) Artículo 50° C) Artículo 51°", sources,
    { "mock://donacion-opciones": licenseEvaluationReal }, "El artículo 50 contempla la justificación por un día.");
  assert.equal(outcome.generated, true); assert.match(outcome.prompt, /Artículo\/s: 50/);
  assert.match(outcome.prompt, /donación de sangre/i); assert.match(outcome.prompt, /Artículo 50°/);
});

test("v3.2: paternidad sin alternativas no adopta normas mencionadas en distractores de otra consulta", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://paternidad-sin-opciones", activo: true }];
  const before = requests.length;
  const outcome = await runWithSources("Según el Decreto Acuerdo 1875/1994, ¿qué artículo regula la licencia por nacimiento para el agente varón y cuántos días hábiles establece?", sources,
    { "mock://paternidad-sin-opciones": licenseEvaluationReal }, "No debe consultarse el modelo ni inferirse aplicabilidad.");
  assert.equal(outcome.generated, false); assert.equal(requests.length, before);
  assert.match(outcome.result.respuesta, /Decreto Acuerdo 1875\/1994: no está incorporada al manifiesto/i);
  assert.doesNotMatch(outcome.result.respuesta, /10 días hábiles|aplicable al régimen docente/i);
});

test("v3.2: consulta de varios artículos expresos conserva ambos artículos completos", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://multi-articulos", activo: true }];
  const outcome = await runWithSources("¿Qué diferencias hay entre los artículos 16 y 20 del Decreto Acuerdo 1092/2015?", sources,
    { "mock://multi-articulos": [...licenciaRegression, ...licenseEvaluationReal] }, "Comparación basada en los dos textos normativos recuperados.");
  assert.equal(outcome.generated, true);
  assert.match(outcome.prompt, /Artículo\/s: 16/);
  assert.match(outcome.prompt, /Artículo\/s: 20/);
  assert.ok(outcome.result.articulos.some((item: any) => String(item.articulo) === "16"));
  assert.ok(outcome.result.articulos.some((item: any) => String(item.articulo) === "20"));
});

test("v3.2: una fuente activa no disponible se distingue de una fuente ausente o inactiva", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://fuente-no-disponible", activo: true }];
  now += 6 * 60_000;
  const before = requests.length;
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => {
    if (url === "mock://manifest") return { version: "temp-unavailable", fuentes: sources };
    throw new Error("document provider unavailable");
  }, groqClient: mockClient });
  const result = await runGroqWorkflow({ pregunta: "¿Qué establece el artículo 20 del Decreto Acuerdo 1092/2015?" });
  assert.equal(requests.length, before); assert.match(result.respuesta, /fuente está activa, pero no pudo descargarse temporalmente/i);
});

test("v3.6: solicitud directa temática resuelve artículo 16 de licencias sin pedir tipo de norma ni usar Groq", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://articulo-16-tematico", activo: true }];
  const outcome = await runWithSources("¿Qué establece el artículo 16 del régimen de licencias docentes?", fuentes,
    { "mock://articulo-16-tematico": licenciaRegression }, "El artículo 16 regula el corto tratamiento.");
  assert.equal(outcome.result.dominio, "licencias"); assert.equal(outcome.generated, false);
  assert.equal(outcome.result.origen, "local_rag"); assert.match(outcome.result.respuesta, /ART[IÍ]CULO 16/); assert.match(outcome.result.respuesta, /veinticinco \(25\) días corridos/);
  assert.notEqual(outcome.result.tipo, "aclaracion");
});

test("v3.2: el filtro de plazo de licencias médicas exige evento de designación y relación temporal", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencia-medica-evento", activo: true }];
  const sourceWithMedicalRules = [...licenciaRegression, ...licenseEvaluationReal];
  const specific = await runWithSources("¿Cuántos días deben transcurrir desde que opté por un cargo para pedir licencia médica?", fuentes,
    { "mock://licencia-medica-evento": sourceWithMedicalRules }, "no se documenta un plazo posterior a optar por el cargo.");
  assert.equal(specific.generated, false); assert.match(specific.result.respuesta, /no se encontró un plazo específico/i);

  const broad = await runWithSources("¿Qué establece el artículo 20 del régimen sobre licencia médica para quien ocupa un cargo docente?", fuentes,
    { "mock://licencia-medica-evento": sourceWithMedicalRules }, "El artículo 20 regula la licencia por largo tratamiento.");
  assert.equal(broad.generated, false, broad.result.respuesta); assert.equal(broad.result.origen, "local_rag");
  assert.match(broad.result.respuesta, /ART[IÍ]CULO 20/); assert.match(broad.result.respuesta, /seis \(6\) meses/);
});

test("v3.2: autoridades se informan solo desde registros documentales, por campo", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://autoridades-licencias", activo: true }];
  const documents = [...licenciaRegression, ...licenseEvaluationReal, ...licenseParticularsReal];
  const blood = await runWithSources("¿Qué artículo y autoridad corresponden a la donación de sangre?", fuentes,
    { "mock://autoridades-licencias": documents }, "no debe llamarse");
  assert.equal(blood.generated, false); assert.match(blood.result.respuesta, /ART[IÍ]CULO 50/);
  assert.match(blood.result.respuesta, /no contiene una fila del artículo 50 con campos otorgante e interviniente/i);
  assert.doesNotMatch(blood.result.respuesta, /Director de la Unidad Escolar|DPRH/);

  const violence = await runWithSources("¿Quién otorga la licencia por violencia de género según el Anexo II?", fuentes,
    { "mock://autoridades-licencias": documents }, "no debe llamarse");
  assert.equal(violence.generated, false); assert.match(violence.result.respuesta, /Director de Nivel/);
  assert.match(violence.result.respuesta, /Director Unidad Escolar/);
  assert.match(violence.result.respuesta, /Autoridad otorgante según la tabla documental “Resumen de Licencia”: Director de Nivel\. Interviniente: Director Unidad Escolar/i);
  assert.doesNotMatch(violence.result.respuesta, /equivalencia hipotética|no está identificada expresamente como Anexo II/i);
  assert.match(violence.result.respuesta, /jerárquico inmediatamente superior/);
  assert.match(violence.result.respuesta, /fila consultada figura en “Resumen de Licencia”/);
});

test("v3.2: la limpieza literal del artículo 45 excluye el encabezado del artículo 46", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://articulo-45-cabecera", activo: true }];
  const result = await runWithSources("¿Cuál es el texto completo del artículo 45 sobre asuntos particulares?", fuentes,
    { "mock://articulo-45-cabecera": licenseParticularsReal }, "no debe llamarse");
  assert.equal(result.generated, false); assert.doesNotMatch(result.result.respuesta, /PARA ACOMPAÑAR AL CÓNYUGE\/CONCUBINO/);
  assert.ok(licenseParticularsReal.some((record: any) => String(record.articulo) === "46"));
  assert.doesNotMatch(result.result.respuesta, /SUPERPOSICIÓN DE HORARIOS/);
});

test("Caso 26: regresión de corto/largo tratamiento y razones particulares", async () => {
  const fuentes = [
    { id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-regresion", activo: true },
    { id: "ley_26206_educacion_nacional", dominio: "general", referencia: "Ley Nacional 26.206", url: "mock://ley-nacional", activo: true },
  ];
  const payloads = { "mock://licencias-regresion": licenciaRegression, "mock://ley-nacional": nationalLaw };
  const short = await runWithSources("¿Cuántos días de licencia por corto tratamiento tiene un docente de Catamarca?", fuentes, payloads, "El artículo 16 concede veinticinco (25) días corridos en el año calendario.");
  assert.equal(short.result.dominio, "licencias"); assert.equal(short.generated, true); assert.ok(short.result.articulos.some((a:any)=>String(a.articulo)==="16"));
  assert.match(short.prompt,/Decreto Acuerdo Nº 1092\/2015/); assert.match(short.prompt,/Artículo\/s: 16/); assert.match(short.prompt,/veinticinco \(25\) días corridos/); assert.doesNotMatch(short.prompt,/Ley Nacional 26\.206/); assert.match(short.result.respuesta,/veinticinco \(25\) días corridos/);

  const long = await runWithSources("¿Cuántos días de licencia por largo tratamiento corresponden a un docente?", fuentes, payloads, "El artículo 20 prevé hasta un año con haberes íntegros, seis meses con el 50% y seis meses sin goce de haberes.");
  assert.equal(long.result.dominio,"licencias"); assert.ok(long.result.articulos.some((a:any)=>String(a.articulo)==="20")); assert.match(long.prompt,/Artículo\/s: 20/); assert.match(long.prompt,/seis \(6\) meses/);

  const particular = await runWithSources("¿Cuántos días por razones particulares puede solicitar un docente?", fuentes, payloads, "El artículo 52 permite hasta dos días de inasistencia al mes y no más de cinco días hábiles al año.");
  assert.equal(particular.result.dominio,"licencias"); assert.equal(particular.generated,false); assert.ok(particular.result.articulos.some((a:any)=>String(a.articulo)==="52")); assert.match(particular.result.respuesta,/ART[IÍ]CULO 52/); assert.match(particular.result.respuesta,/DOS \(2\) días/); assert.match(particular.result.respuesta,/CINCO \(5\) días hábiles/);
});

test("Caso 27: regresión de derechos y deberes bajo Ley Provincial 3122", async () => {
  const fuentes = [
    { id: "estatuto_docente_provincial", dominio: "estatuto", referencia: "Ley Nº 3122 – Estatuto del Docente Provincial", url: "mock://estatuto-3122", activo: true },
    { id: "ley_26206_educacion_nacional", dominio: "general", referencia: "Ley Nacional 26.206", url: "mock://ley-nacional", activo: true },
  ];
  const payloads = { "mock://estatuto-3122": estatutoRegression, "mock://ley-nacional": nationalLaw };
  const duties = await runWithSources("¿Qué deberes tiene el personal docente según el Estatuto Provincial Ley 3122?", fuentes, payloads, "El artículo 5 enumera los deberes del personal docente, entre ellos desempeñar con dignidad, eficiencia y lealtad las funciones del cargo.");
  assert.equal(duties.result.dominio,"estatuto"); assert.ok(duties.result.referencias.some((x:string)=>x.includes("3122"))); assert.match(duties.prompt,/Ley Nº 3122/); assert.match(duties.prompt,/Artículo\/s: 5/); assert.match(duties.prompt,/dignidad, eficiencia y lealtad/); assert.doesNotMatch(duties.prompt,/Ley Nacional 26\.206/);
  const rights = await runWithSources("¿Qué derechos reconoce la Ley Provincial 3122 al docente?", fuentes, payloads, "El artículo 6 reconoce, entre otros, estabilidad en el cargo y el goce de una remuneración y jubilación justas.");
  assert.equal(rights.result.dominio,"estatuto"); assert.match(rights.prompt,/Artículo\/s: 6/); assert.match(rights.prompt,/La estabilidad en el cargo/); assert.match(rights.prompt,/remuneración y jubilación justas/); assert.match(rights.result.respuesta,/estabilidad en el cargo/);
});

test("Caso 28: regresión de coberturas 636/3335 y movilidad 533", async () => {
  const fuentes = [
    { id: "coberturas_decreto_636", dominio: "coberturas", referencia: "Decreto Acuerdo 636/2021 y Resolución RESRH-2021-3335-E-CAT-MTRH", url: "mock://docs/decreto_636_coberturas_actualizado_res3335.json", activo: true },
    { id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://docs/decreto_533_2021_movilidad_docente.json", activo: true },
  ];
  const payloads = { [fuentes[0].url]: coberturas636, [fuentes[1].url]: decreto533 };
  const coverage = await runWithSources("¿Cómo se ofrecen los cargos interinos y suplentes mediante una Asamblea Pública?", fuentes, payloads, "El Decreto 636 regula el sistema de asambleas públicas para cubrir cargos interinos y suplentes.");
  assert.equal(coverage.result.dominio,"coberturas"); assert.ok(coverage.result.referencias.some((x:string)=>x.includes("636"))); assert.match(coverage.prompt,/Asamblea Pública/); assert.match(coverage.prompt,/cargos/); assert.match(coverage.prompt,/interino.*suplente/i);
  const replaced = await runWithSources("¿Qué anexo del Decreto Acuerdo 636/2021 modifica la Resolución RESRH-2021-3335-E-CAT-MTRH para Educación Secundaria?", fuentes, payloads, "El artículo 1 de la Resolución reemplaza el Anexo II del Decreto 636/2021 para Educación Secundaria.");
  assert.equal(replaced.result.dominio,"coberturas"); assert.match(replaced.prompt,/RESRH-2021-3335/); assert.match(replaced.prompt,/Artículo\/s: Decreto Artículo 2/); assert.match(replaced.prompt,/reemplazado por el presente Anexo II/);
  const mobility = await runWithSources("¿Qué establece el Decreto 533/2021 sobre movilidad docente y el cambio de suplente a interino?", fuentes, payloads, "El artículo 6 faculta el cambio automático de suplente a interino en las condiciones del Decreto 533/2021.");
  assert.equal(mobility.result.dominio,"coberturas"); assert.ok(mobility.result.referencias.some((x:string)=>x.includes("533/2021"))); assert.match(mobility.prompt,/Decreto Acuerdo N.º 533\/2021/); assert.match(mobility.prompt,/Artículo\/s: Decreto Artículo 6/); assert.doesNotMatch(mobility.prompt,/RESRH-2021-3335/);
  const fetched = [...coverage.fetched,...replaced.fetched,...mobility.fetched]; assert.ok(fetched.includes("mock://docs/decreto_636_coberturas_actualizado_res3335.json")); assert.ok(fetched.includes("mock://docs/decreto_533_2021_movilidad_docente.json")); assert.equal(fetched.some((x)=>x.includes("decreto_636_coberturas_docentes.json")),false);
});

test("Caso 29: regresión de servicios, beneficios, contactos y app SIDCA", async () => {
  const fuentes = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Información institucional disponible en la App SiDCa", url: "mock://servicios-sidca", activo: true }];
  const payloads = { "mock://servicios-sidca": serviciosSidca };
  const scenarios = [
    { q: "¿Dónde veo las capacitaciones y cursos disponibles?", id: "sidca_capacitaciones", evidence: /Aula Virtual/, answer: "Las capacitaciones están en Información > Capacitaciones. Allí se consultan cursos disponibles, aprobados y el registro de asistencia." },
    { q: "¿Cómo obtengo mi certificado de una capacitación?", id: "sidca_certificados", evidence: /5493834325816/, answer: "Consultá en Información > Capacitaciones > Cursos Aprobados. Para entrega, el contacto indicado es 5493834325816; la impresión figura como no disponible." },
    { q: "¿Cómo accedo a los beneficios de la Red de Convenios?", id: "sidca_red_convenios", evidence: /credencial digital/, answer: "La app indica ingresar en Beneficios > Red de Convenios y presentar la credencial digital para acceder a los beneficios." },
    { q: "¿Dónde encuentro los contactos institucionales y la sede de SiDCa?", id: "sidca_contactos_institucionales", evidence: /Ayacucho 227/, answer: "Los contactos están en Nosotros > Contacto. La sede central informada está en Ayacucho 227 - 1° Piso, San Fernando del Valle de Catamarca." },
    { q: "¿Qué secciones principales tiene la app SiDCa?", id: "sidca_servicios_home_resumen", evidence: /Nosotros.*Información.*Asesoramiento.*Beneficios/s, answer: "La app organiza sus servicios en Nosotros, Información, Asesoramiento y Beneficios." },
  ];
  for (const item of scenarios) {
    const outcome = await runWithSources(item.q, fuentes, payloads, item.answer);
    assert.equal(outcome.result.dominio,"servicios"); assert.equal(outcome.generated,false); assert.ok(outcome.result.articulos.length>0);
    assert.match(outcome.result.respuesta,item.evidence); assert.doesNotMatch(outcome.result.respuesta,/horario.*\d{2}:\d{2}/i);
  }
});

test("v3 auditoría: descarga de certificado usa su ficha y no sustituye la respuesta por capacitaciones", async () => {
  const fuentes = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Información institucional disponible en la App SiDCa", url: "mock://certificado-especifico", activo: true }];
  const outcome = await runWithSources("¿Cómo descargo el certificado de una capacitación?", fuentes, { "mock://certificado-especifico": serviciosSidca }, "no debe llamarse");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /La ficha documental “Certificados de cursos y entrega de certificados” indica:/);
  assert.match(outcome.result.respuesta, /no confirma que la ruta ni el estado de impresión reflejen la versión actual/i);
  assert.doesNotMatch(outcome.result.respuesta, /Aula Virtual|cursos disponibles/i);
  assert.ok(outcome.result.referencias.some((reference: string) => /Certificados de cursos y entrega de certificados/.test(reference)));
});

test("auditoría final: sin sidca_certificados no usa una ficha de capacitaciones como sustituto", async () => {
  const fuentes = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Información institucional disponible en la App SiDCa", url: "mock://solo-capacitaciones", activo: true }];
  const trainingOnly = { ...serviciosSidca, servicios: serviciosSidca.servicios.filter((item: any) => item.id !== "sidca_certificados") };
  const outcome = await runWithSources("¿Cómo descargo el certificado de una capacitación?", fuentes, { "mock://solo-capacitaciones": trainingOnly }, "no debe llamarse");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /no encontré una ficha documental específica de certificados/i);
  assert.match(outcome.result.respuesta, /no permite inferir el procedimiento/); assert.equal(outcome.result.articulos.length, 0); assert.deepEqual(outcome.result.referencias, []);
  assert.doesNotMatch(outcome.result.respuesta, /Aula Virtual|Cursos Aprobados|botón|sección/);
});

test("v3 auditoría: certificados sin procedimiento documentado informan la carencia sin inventar navegación", async () => {
  const fuentes = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Información institucional disponible en la App SiDCa", url: "mock://certificado-sin-procedimiento", activo: true }];
  const incomplete = { ...serviciosSidca, servicios: serviciosSidca.servicios.map((item: any) => {
    if (item.id !== "sidca_certificados") return item;
    const { respuesta_sugerida: _omitted, ...withoutProcedure } = item; return withoutProcedure;
  }) };
  const outcome = await runWithSources("¿Cómo descargo el certificado de una capacitación?", fuentes, { "mock://certificado-sin-procedimiento": incomplete }, "no debe llamarse");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /no incluye una respuesta_sugerida/i);
  assert.doesNotMatch(outcome.result.respuesta, /botón|descargar desde|ir a la sección/i);
});

test("v3.3 error 1: ficha actualizada confirma descarga no habilitada sin advertencia obsoleta", async () => {
  const sources = [{ id: "servicios_sidca_app", dominio: "servicios", referencia: "Información institucional disponible en la App SiDCa", url: "mock://certificado-actual", activo: true }];
  const question = "Como descargo mi certificado de capacitacion desde la app SIDCA?";
  const current = await runWithSources(question, sources, { "mock://certificado-actual": servicesCertificatesUpdated }, "no debe llamarse");
  assert.equal(current.generated, false);
  assert.equal(current.result.respuesta, "Actualmente, la descarga de certificados de capacitación no se encuentra habilitada en la App SiDCa. Podés consultar tus cursos aprobados en Información > Capacitaciones > Cursos Aprobados. Para consultas sobre la entrega de certificados, comunicate por WhatsApp al 5493834325816.");
  assert.doesNotMatch(current.result.respuesta, /no puedo confirmar|actualizar y validar|no confirma que la ruta/i);
  const attendance = await runWithSources("¿Cómo solicito una constancia de asistencia presencial?", sources, { "mock://certificado-actual": servicesCertificatesUpdated }, "no debe llamarse");
  assert.equal(attendance.generated, false); assert.match(attendance.result.respuesta, /no describe|no encontré una ficha documental/i);
  assert.doesNotMatch(attendance.result.respuesta, /descarga de certificados.*no se encuentra habilitada|Cursos Aprobados/i);
  const legacy = await runWithSources("¿Cómo descargo el certificado de una capacitación?", sources, { "mock://certificado-actual": serviciosSidca }, "no debe llamarse");
  assert.match(legacy.result.respuesta, /no confirma que la ruta ni el estado de impresión reflejen la versión actual/i);
});

test("v3.3 error 2: reconcilia la letra de una respuesta con el contenido de la opción", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015 – Régimen de Licencias Docentes", url: "mock://opciones-crecida", activo: true }];
  const labels = ["A)", "A.", "(A)", "A:", "A-"];
  for (const label of labels) {
    const question = "Un docente de una escuela rural no puede llegar por una crecida extraordinaria que corta el único acceso. ¿Qué artículo permite justificar la inasistencia? A) Artículo 35. B) Artículo 41. C) Artículo 49. D) Artículo 52.";
    const before = requests.length;
    const outcome = await runWithSources(question, sources, { "mock://opciones-crecida": licenseAuthoritiesReal }, `${label} Artículo 49.`);
    assert.equal(outcome.generated, true);
    assert.equal(requests.length, before + 1, "la corrección no debe generar una segunda llamada a Groq");
    assert.match(outcome.result.respuesta, /C[).:\-] Artículo 49\./, label);
    assert.doesNotMatch(outcome.result.respuesta, /A[).:\-] Artículo 49\./, label);
  }
  const reordered = await runWithSources("¿Qué artículo permite justificar la inasistencia por una crecida extraordinaria? C) Artículo 49. A) Artículo 52. B) Artículo 35.", sources,
    { "mock://opciones-crecida": licenseAuthoritiesReal }, "A) Artículo 49.");
  assert.match(reordered.result.respuesta, /C\) Artículo 49/);
  const differentAuthority = await runWithSources("Según el régimen de licencias docentes y las razones extraordinarias del artículo 49, ¿cuál opción coincide con el texto? A) Artículo 49, Secretario de Unidad Escolar. B) Artículo 49, Director de Unidad Escolar.", sources,
    { "mock://opciones-crecida": licenseAuthoritiesReal }, "A) Artículo 49, Director de Unidad Escolar.");
  assert.match(differentAuthority.result.respuesta, /B\) Artículo 49, Director de Unidad Escolar/);
  const differentPeriod = await runWithSources("En la licencia por fallecimiento de familiar, ¿qué plazo indica el artículo 48? A) Artículo 48, cinco días. B) Artículo 48, diez días.", sources,
    { "mock://opciones-crecida": licenseAuthoritiesReal }, "A) Artículo 48, diez días.");
  assert.match(differentPeriod.result.respuesta, /B\) Artículo 48, diez días/);
  const multiBefore = requests.length;
  const multi = await runWithSources("¿Qué opciones citan artículos del régimen de licencias docentes? Seleccione las dos opciones correctas: A) Artículo 49. B) Artículo 35. C) Artículo 48. D) Artículo 52.", sources,
    { "mock://opciones-crecida": licenseAuthoritiesReal }, "A y C");
  assert.equal(multi.generated, true); assert.equal(requests.length, multiBefore + 1);
  assert.equal(multi.result.error, "option_mapping_ambiguous");
  assert.match(multi.result.respuesta, /no puedo asociar de manera inequívoca/i);
});

test("v3.4 runtime: corrige la letra en una respuesta Groq con Markdown y conserva la cita normativa", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://opciones-crecida-markdown", activo: true }];
  const question = "Un docente de una escuela rural no puede llegar a trabajar por una crecida extraordinaria de un rio que corta el unico acceso. Comunica oportunamente la situacion y puede comprobarla. Que articulo permite justificar la inasistencia? A) Articulo 35. B) Articulo 41. C) Articulo 49. D) Articulo 52.";
  const answer = `La justificación de la inasistencia por la crecida extraordinaria del río está contemplada en el **Artículo 49°** del Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes.\n\n> **[ARTÍCULO 49°]**\n> *La justificación de inasistencia motivadas por fenómenos meteorológicos y casos de fuerza mayor debidamente comprobados serán acordadas conforme el presente artículo.*\n\nPor lo tanto, la respuesta correcta es **A) Artículo 49**.`;
  const before = requests.length;
  const outcome = await runWithSources(question, sources, { "mock://opciones-crecida-markdown": licenseAuthoritiesReal }, answer);
  assert.equal(outcome.generated, true); assert.equal(requests.length, before + 1);
  assert.equal(outcome.result.tipo, "respuesta_ia");
  assert.match(outcome.result.respuesta, /\*\*C\) Artículo 49\*\*/);
  assert.doesNotMatch(outcome.result.respuesta, /\*\*A\) Artículo 49\*\*/);
  assert.match(outcome.result.respuesta, /\*\*Artículo 49°\*\* del Decreto Acuerdo Nº 1092\/2015/);
  assert.match(outcome.result.respuesta, /\[ARTÍCULO 49°\]/);
});

test("v3.3 error 3 y 5: artículos inequívocos y consultas temáticas de paternidad responden localmente", async () => {
  const docs = { licencias_generales_decreto_1875_1994_modificado_153_2019: paternityReal };
  const direct = await runWithCurrentManifest("Que establece el articulo 57 del Decreto 1875/1994 de Catamarca modificado en 2019 sobre licencia por paternidad?", docs, "no debe llamarse");
  assert.equal(direct.generated, false); assert.match(direct.result.respuesta, /Artículo 57 del Decreto Acuerdo N\.º 1875\/1994, modificado por el artículo 2 del Decreto Acuerdo 153\/2019/i);
  assert.match(direct.result.respuesta, /10 días hábiles.*15 días hábiles/s); assert.match(direct.result.respuesta, /régimen general de la Administración Pública Provincial/i);
  assert.match(direct.result.respuesta, /aplicación específica.*Decreto Acuerdo 1092\/2015.*no está confirmada/i); assert.doesNotMatch(direct.result.respuesta, /trámite|presentar solicitud/i);
  const thematic = await runWithCurrentManifest("Soy docente de Catamarca, cuantos dias me corresponden por licencia de paternidad?", docs, "no debe llamarse");
  assert.equal(thematic.generated, false); assert.match(thematic.result.respuesta, /10 días hábiles.*15 días hábiles/s);
  assert.match(thematic.result.respuesta, /aplicación específica.*1092\/2015/i); assert.doesNotMatch(thematic.result.respuesta, /guarda adoptiva|artículo 36/);
  const multipleChoice = await runWithCurrentManifest("¿Qué licencia corresponde por nacimiento? A) Artículo 36. B) Artículo 57, 10 días hábiles. C) Artículo 48.", docs, "no debe llamarse");
  assert.equal(multipleChoice.generated, false); assert.match(multipleChoice.result.respuesta, /^Opción B\)/);
});

test("v3.3 error 4: la norma modificatoria se explica desde sus metadatos y limita el fallback", async () => {
  const docs = { licencias_generales_decreto_1875_1994_modificado_153_2019: paternityReal };
  const outcome = await runWithCurrentManifest("Que modifica el Decreto Acuerdo 153/2019 de Catamarca?", docs, "no debe llamarse");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /153\/2019 dispone.*artículo 36.*artículo 57/s);
  assert.match(outcome.result.respuesta, /El Decreto Acuerdo 153\/2019 dispone las siguientes modificaciones: su artículo 1 modifica el artículo 36 del Decreto Acuerdo N\.º 1875\/1994[\s\S]*; y su artículo 2 modifica el artículo 57/s);
  assert.doesNotMatch(outcome.result.respuesta, /153\/2019 modifica el artículo 1 de Decreto Acuerdo 153\/2019/i);
  assert.match(outcome.result.respuesta, /guarda con fines adoptivos.*nacimiento de hijo/i);
  assert.doesNotMatch(outcome.result.respuesta, /beneficios tienen los afiliados|turismo|casa del docente/i);
});

test("RAG v3.3 final: separa artículos originales y modificatorios sin fingir transcripción literal", async () => {
  const docs = { licencias_generales_decreto_1875_1994_modificado_153_2019: paternityReal };
  const article1 = await runWithCurrentManifest("¿Qué establece el artículo 1 del Decreto 153/2019?", docs, "no debe llamarse");
  assert.equal(article1.generated, false); assert.match(article1.result.respuesta, /artículo 1 del Decreto Acuerdo 153\/2019 modifica el artículo 36 del Decreto Acuerdo N\.º 1875\/1994/i);
  assert.match(article1.result.respuesta, /extracto documental.*no es una transcripción literal completa/i);
  assert.doesNotMatch(article1.result.respuesta, /artículo 1 del Decreto 1875\/1994/);
  const article2 = await runWithCurrentManifest("¿Qué establece el artículo 2 del Decreto 153/2019?", docs, "no debe llamarse");
  assert.equal(article2.generated, false); assert.match(article2.result.respuesta, /artículo 2 del Decreto Acuerdo 153\/2019 modifica el artículo 57 del Decreto Acuerdo N\.º 1875\/1994/i);
  assert.match(article2.result.respuesta, /extracto documental.*no es una transcripción literal completa/i);
  const original57 = await runWithCurrentManifest("¿Qué establece el artículo 57 del Decreto 1875/1994?", docs,
    "El artículo 57 del Decreto Acuerdo 1875/1994 establece la licencia por nacimiento para el agente varón.");
  assert.equal(original57.generated, true); assert.match(original57.prompt, /Decreto Acuerdo N\.º 1875\/1994/);
  assert.match(original57.prompt, /Artículo\/s: 57/); assert.doesNotMatch(original57.prompt, /Artículo\/s: 36/);
  assert.match(original57.result.respuesta, /Decreto Acuerdo 1875\/1994/);
  const modifies = await runWithCurrentManifest("¿Qué modifica el Decreto 153/2019?", docs, "no debe llamarse");
  assert.equal(modifies.generated, false); assert.match(modifies.result.respuesta, /su artículo 1 modifica el artículo 36/);
  assert.match(modifies.result.respuesta, /su artículo 2 modifica el artículo 57/);
  const wrong57 = await runWithCurrentManifest("¿Qué establece el artículo 57 del Decreto 153/2019?", docs, "no debe llamarse");
  assert.equal(wrong57.generated, false); assert.match(wrong57.result.respuesta, /Decreto 153\/2019.*no contiene el\/los artículo\/s solicitado\/s: 57/i);
  assert.doesNotMatch(wrong57.result.respuesta, /Artículo 57 del Decreto 153\/2019 establece/i);
});

test("RAG v3.3 final: la respuesta local de paternidad cede ante consultas de varias disposiciones", async () => {
  const docs = {
    licencias_generales_decreto_1875_1994_modificado_153_2019: paternityReal,
    licencias_docentes_provincial: licenseEvaluationReal,
  };
  const originalArticles = await runWithCurrentManifest("¿Qué establecen los artículos 36 y 57 del Decreto 1875/1994?", docs,
    "Los artículos 36 y 57 del Decreto Acuerdo 1875/1994 regulan guarda con fines adoptivos y nacimiento de hijo/a.");
  assert.equal(originalArticles.generated, true); assert.match(originalArticles.prompt, /Artículo\/s: 36/); assert.match(originalArticles.prompt, /Artículo\/s: 57/);
  assert.match(originalArticles.prompt, /aplicación específica.*no está confirmada/i);
  assert.match(originalArticles.result.respuesta, /artículos 36 y 57/);
  const topics = await runWithCurrentManifest("¿Qué diferencias existen entre paternidad y guarda con fines adoptivos?", docs,
    "La guarda con fines adoptivos está resumida en el artículo 36 del Decreto 1875/1994; la licencia por nacimiento está resumida en su artículo 57.");
  assert.equal(topics.generated, true); assert.match(topics.prompt, /Artículo\/s: 36/); assert.match(topics.prompt, /Artículo\/s: 57/);
  assert.match(topics.prompt, /aplicación específica.*no está confirmada/i);
  assert.match(topics.result.respuesta, /artículo 36.*artículo 57/s);
  const comparisonQuestion = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019";
  const beforeComparison = requests.length;
  const crossRegime = await runWithCurrentManifest(comparisonQuestion, docs,
    "El artículo 27 del Decreto Acuerdo 1092/2015 establece hasta 120 días corridos de licencia por maternidad en el régimen docente. El artículo 57 del Decreto Acuerdo 1875/1994, modificado por el Decreto Acuerdo 153/2019, contempla 10 días hábiles por nacimiento y 15 en los supuestos previstos; corresponde al régimen general de la Administración Pública Provincial. La aplicación específica de esta licencia de paternidad al personal docente no está confirmada.");
  assert.equal(crossRegime.generated, true); assert.equal(requests.length, beforeComparison + 1);
  assert.match(crossRegime.prompt, /Decreto Acuerdo Nº 1092\/2015[\s\S]*Artículo\/s: 27/);
  assert.match(crossRegime.prompt, /Decreto Acuerdo Nº 1875\/1994[\s\S]*Artículo\/s: 57/);
  assert.match(crossRegime.prompt, /Decreto Acuerdo 153\/2019/);
  assert.match(crossRegime.prompt, /ciento veinte \(120\) días corridos/); assert.match(crossRegime.prompt, /10 días hábiles/); assert.match(crossRegime.prompt, /15 días hábiles/);
  assert.match(crossRegime.prompt, /régimen general de la Administración Pública Provincial/i);
  assert.match(crossRegime.prompt, /aplicación específica.*no está confirmada/i);
  assert.match(crossRegime.result.respuesta, /120 días corridos/); assert.match(crossRegime.result.respuesta, /10 días hábiles.*15/i);
  assert.match(crossRegime.result.respuesta, /régimen docente.*régimen general/s);
  assert.match(crossRegime.result.respuesta, /aplicación específica.*no está confirmada/i);
  const citedDecrees = Array.from(crossRegime.result.respuesta.matchAll(/Decreto Acuerdo (\d{2,5}\/\d{4})/gi), (match: any) => match[1]);
  assert.deepEqual(Array.from(new Set(citedDecrees)).sort(), ["1092/2015", "153/2019", "1875/1994"]);
  const missingMaternityArticle = await runWithCurrentManifest(comparisonQuestion,
    { ...docs, licencias_docentes_provincial: licenseEvaluationReal.filter((record: any) => String(record.articulo) !== "27") },
    "No debe responderse una comparación sin el artículo 27.");
  assert.equal(missingMaternityArticle.generated, false);
  assert.match(missingMaternityArticle.result.respuesta, /no contiene el\/los artículo\/s solicitado\/s: 27/i);
  assert.doesNotMatch(missingMaternityArticle.result.respuesta, /120 días corridos|10 días hábiles/);
});

test("v3.4 runtime: valida citas originales, modificatorias, Markdown y discrepancia 56/57", async () => {
  const docs = {
    licencias_generales_decreto_1875_1994_modificado_153_2019: paternityReal,
    licencias_docentes_provincial: licenseEvaluationReal,
  };
  const query = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019";
  const answers = [
    "Decreto 1092/2015, artículo 27: hasta 120 días corridos. Decreto 1875/1994, artículo 57: 10 o 15 días hábiles. El Decreto 153/2019 es la norma modificatoria.",
    "**Artículo 27°** del Decreto Acuerdo Nº\u202F1092/2015 prevé hasta 120 días corridos. **Artículo 57°** del Decreto Acuerdo Nº\u00A01875/1994, modificado por Decreto Acuerdo Nº\u202F153/2019, prevé 10 o 15 días hábiles.",
    "El Decreto 153/2019, artículo 2, modifica el artículo 57 del Decreto 1875/1994.",
    "El artículo 2 del Decreto 153/2019 ordena modificar el artículo 57 del Decreto 1875/1994. La redacción publicada lleva el encabezado «ARTICULO 56», pero esa mención describe una discrepancia de encabezado y no atribuye el beneficio al artículo 56.",
  ];
  for (const answer of answers) {
    const before = requests.length;
    const outcome = await runWithCurrentManifest(query, docs, answer);
    assert.equal(requests.length, before + 1);
    assert.equal(outcome.result.tipo, "respuesta_ia", `${JSON.stringify(answer)} => ${outcome.result.error || outcome.result.respuesta}`);
    assert.equal(outcome.generated, true);
  }
  const beforeRejected = requests.length;
  const rejected = await runWithCurrentManifest(query, docs,
    "El artículo 27 del Decreto Acuerdo 1092/2015 contiene 120 días corridos; el artículo 57 del Decreto Acuerdo 1875/1994 contempla 10 días hábiles. El artículo 999 del Decreto Acuerdo 777/2020 dispone otra regla.");
  assert.equal(requests.length, beforeRejected + 1);
  assert.equal(rejected.result.error, "unsupported_normative_citation_rejected");
  assert.match(rejected.result.respuesta, /fragmentos documentales verificados para comparar/i);
  assert.match(rejected.result.respuesta, /Artículo 27 del Decreto Acuerdo Nº 1092\/2015/);
  assert.match(rejected.result.respuesta, /Artículo 57 del Decreto Acuerdo N\.º 1875\/1994/);
  assert.match(rejected.result.respuesta, /ciento veinte \(120\) días corridos/);
  assert.match(rejected.result.respuesta, /10 días hábiles.*15 días hábiles/s);
  assert.match(rejected.result.respuesta, /aplicación específica.*no está confirmada/i);
  assert.doesNotMatch(rejected.result.respuesta, /777\/2020|artículo 999/i);
});

test("v3.4 seguridad: la discrepancia 56/57 exige explicación, identidad original y atribución correcta", async () => {
  const docs = {
    licencias_generales_decreto_1875_1994_modificado_153_2019: paternityReal,
    licencias_docentes_provincial: licenseEvaluationReal,
  };
  const query = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019";
  const accepted = await runWithCurrentManifest(query, docs,
    "El artículo 27 del Decreto 1092/2015 establece hasta 120 días corridos; el artículo 57 del Decreto 1875/1994 establece 10 días hábiles por nacimiento.");
  assert.equal(accepted.result.tipo, "respuesta_ia", accepted.result.error || accepted.result.respuesta);
  assert.equal(accepted.generated, true);

  const explained = await runWithCurrentManifest(query, docs,
    "El artículo 2 del Decreto 153/2019 ordena modificar el artículo 57 del Decreto 1875/1994. La redacción publicada lleva el encabezado «ARTICULO 56», pero esa mención describe una discrepancia de encabezado y no atribuye el beneficio al artículo 56.");
  assert.equal(explained.result.tipo, "respuesta_ia", explained.result.error || explained.result.respuesta);
  assert.equal(explained.generated, true);

  const invalidAnswers = [
    "El artículo 56 del Decreto 1875/1994 establece la licencia por paternidad y concede 10 días hábiles.",
    "El artículo 57 del Decreto 1875/1994, modificado por el artículo 2 del Decreto 153/2019, establece 10 días hábiles. La redacción publicada lleva el encabezado «ARTICULO 56», pero esa mención describe una discrepancia documental y no atribuye el beneficio al artículo 56. El artículo 56 del Decreto 1875/1994 establece la licencia por paternidad y concede 10 días.",
    "El artículo 2 del Decreto 153/2019 modifica el artículo 57 del Decreto 1875/1994. La redacción publicada del Decreto 153/2019 lleva el encabezado «ARTICULO 56», pero esa mención describe una discrepancia documental y no atribuye el beneficio al artículo 56.",
  ];
  const originalWarn = console.warn;
  let diagnostic = "";
  try {
    console.warn = ((...args: unknown[]) => {
      if (String(args[0]).includes("unsupported_normative_citation_rejected")) diagnostic = String(args[1] || "");
    }) as typeof console.warn;
    for (const answer of invalidAnswers) {
      const before = requests.length;
      const rejected = await runWithCurrentManifest(query, docs, answer);
      assert.equal(requests.length, before + 1, "la validación no debe realizar una segunda llamada a Groq");
      assert.equal(rejected.result.error, "unsupported_normative_citation_rejected");
    }
  } finally {
    console.warn = originalWarn;
  }
  const parsedDiagnostic = JSON.parse(diagnostic);
  assert.ok(parsedDiagnostic.unsupported_norm_article_pairs.some((pair: any) => pair.article === "56"));
  assert.ok(parsedDiagnostic.unsupported_article_numbers.some((item: any) => item.article === "56"));
});

test("v3.5: carga JSON v1.11 real y compara localmente los artículos 27 y 57", async () => {
  assert.equal(manifestV111Real.version, "1.11.0");
  assert.equal(manifestV111Real.fuentes.length, 16);
  assert.equal(manifestV111Real.fuentes.filter((source: any) => source.activo === true).length, 11);
  assert.equal(licenseV111Real.length, 87);
  assert.equal(paternityV111Real.length, 2);
  const comparison = await runWithStructuredV111("Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019.");
  assert.equal(comparison.groqCalls, 0);
  assert.equal(comparison.result.tipo, "respuesta_local");
  assert.equal(comparison.result.origen, "local_rag");
  assert.equal(comparison.result.articulos.length, 2);
  assert.deepEqual(comparison.result.articulos.map((item: any) => String(item.articulo)).sort(), ["27", "57"]);
  assert.match(comparison.result.respuesta, /maternidad.*artículo 27.*1092\/2015/i);
  assert.match(comparison.result.respuesta, /paternidad.*artículo 57.*1875\/1994.*artículo 2 del Decreto Acuerdo 153\/2019/i);
  assert.match(comparison.result.respuesta, /120 días corridos/);
  assert.match(comparison.result.respuesta, /10 días hábiles/);
  assert.match(comparison.result.respuesta, /artículo 27 del Decreto Acuerdo Nº 1092\/2015/);
  assert.match(comparison.result.respuesta, /artículo 2 del Decreto Acuerdo 153\/2019/);
  assert.doesNotMatch(comparison.result.respuesta, /artículo 56/i);
  assert.equal(comparison.fetched.filter((url: string) => url === "mock://regimen-v111").length, 1);
  assert.equal(comparison.fetched.filter((url: string) => url === "mock://paternidad-v111").length, 1);
});

test("v3.5: comparación temática sin numeración conserva ambas identidades y el orden solicitado", async () => {
  const forward = await runWithStructuredV111("Compará la licencia por maternidad y la licencia por paternidad.");
  assert.equal(forward.groqCalls, 0); assert.equal(forward.result.articulos.length, 2);
  assert.ok(forward.result.respuesta.indexOf("maternidad — artículo 27") < forward.result.respuesta.indexOf("paternidad — artículo 57"));
  const reverse = await runWithStructuredV111("¿Qué diferencias hay entre la licencia por paternidad y la licencia por maternidad?");
  assert.equal(reverse.groqCalls, 0); assert.equal(reverse.result.articulos.length, 2);
  assert.ok(reverse.result.respuesta.indexOf("paternidad — artículo 57") < reverse.result.respuesta.indexOf("maternidad — artículo 27"));
});

test("v3.5: la tabla separa plazos ordinarios, máximos, supuestos y días adicionales", async () => {
  const comparison = await runWithStructuredV111("Compara maternidad y paternidad por nacimiento ordinario, prematuro y múltiple.");
  assert.equal(comparison.groqCalls, 0);
  const answer = comparison.result.respuesta;
  assert.match(answer, /Hasta 120 días corridos/);
  assert.match(answer, /Máximo posparto ordinario.*90 días corridos/);
  assert.match(answer, /135 días corridos.*supervivencia del niño/i);
  assert.match(answer, /10 días corridos adicionales.*cada alumbramiento posterior al primero/i);
  assert.match(answer, /15 días hábiles.*plazo documentado para este supuesto; no señalado como adicional/i);
  assert.match(answer, /Nacimiento débil congénito.*15 días hábiles/i);
  assert.match(answer, /10 días hábiles/);
  assert.doesNotMatch(answer, /Hasta 10 días hábiles/);
});

test("v3.5: null, condiciones, alcance, aplicación docente y fuentes quedan expresos", async () => {
  const comparison = await runWithStructuredV111("Compara maternidad y paternidad, incluida la defunción fetal y la aplicabilidad docente.");
  assert.equal(comparison.groqCalls, 0);
  const answer = comparison.result.respuesta;
  assert.match(answer, /Defunción fetal.*30 días adicionales/);
  assert.match(answer, /Inicio.*Octavo mes de embarazo/);
  assert.match(answer, /Documentación.*Certificado médico/);
  assert.match(answer, /Supervivencia del niño/i);
  assert.match(answer, /No especificado en la información documental consultada; no permite concluir que el derecho no exista/);
  assert.match(answer, /aplicación docente.*respaldo normativo específico permanece pendiente/i);
  assert.match(answer, /no constituye acreditación jurídica independiente/i);
  assert.match(answer, /Ámbitos documentados:[\s\S]*docente[\s\S]*administracion_publica_provincial/i);
  assert.match(answer, /fuentes? documentales/i);
  assert.match(answer, /https:\/\/digesto\.catamarca\.gob\.ar\/digesto\/crearpdf\/decreto\/3678/);
  assert.match(answer, /https:\/\/digesto\.catamarca\.gob\.ar\/decreto\/decreto_detail\/3385/);
  assert.match(answer, /no constituyen transcripciones literales completas/i);
  assert.doesNotMatch(answer, /artículo 56/i);
});

test("v3.5: si falta una fuente o metadata estructurada no se inventa una comparación local", async () => {
  const question = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019.";
  const missingSource = await runWithStructuredV111(question, { includePaternity: false });
  assert.equal(missingSource.groqCalls, 0);
  assert.doesNotMatch(missingSource.result.respuesta, /10 días hábiles|15 días hábiles/);
  const withoutMetadata = licenseV111Real.map((record: any) => { const copy = { ...record }; delete copy.datos_estructurados; return copy; });
  const missingMetadata = await runWithStructuredV111(question, { docente: withoutMetadata, paternity: paternityV111Real,
    answer: "La respuesta generada no puede comparar con fiabilidad los campos estructurados ausentes." });
  assert.equal(missingMetadata.groqCalls, 1);
  assert.notEqual(missingMetadata.result.tipo, "respuesta_local");
});

test("v3.5: metadatos malformados o contradictorios conservan el flujo híbrido", async () => {
  const question = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019.";
  const malformed = structuredClone(paternityV111Real);
  malformed.find((record: any) => Number(record.articulo) === 57).datos_estructurados.plazo_ordinario.dias = "diez";
  const malformedResult = await runWithStructuredV111(question, { paternity: malformed,
    answer: "No hay una comparación estructurada validada para estos documentos." });
  assert.equal(malformedResult.groqCalls, 1);
  assert.notEqual(malformedResult.result.tipo, "respuesta_local");
  const contradictory = structuredClone(paternityV111Real);
  contradictory.find((record: any) => Number(record.articulo) === 57).datos_estructurados.norma = "153/2019";
  const contradictoryResult = await runWithStructuredV111(question, { paternity: contradictory,
    answer: "No hay una comparación estructurada validada para estos documentos." });
  assert.equal(contradictoryResult.groqCalls, 1);
  assert.notEqual(contradictoryResult.result.tipo, "respuesta_local");
});

test("v3.5: rechaza valores estructurados no respaldados por el contenido normativo", async () => {
  const question = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019.";
  const mutations = [
    (docs: any) => { docs.docente.find((record: any) => String(record.articulo) === "27").datos_estructurados.plazo_ordinario.dias = 150; },
    (docs: any) => { docs.docente.find((record: any) => String(record.articulo) === "27").datos_estructurados.plazo_ordinario.unidad = "habiles"; },
    (docs: any) => { docs.paternity.find((record: any) => String(record.articulo) === "57").datos_estructurados.plazo_ordinario.dias = 20; },
    (docs: any) => {
      const data = docs.docente.find((record: any) => String(record.articulo) === "27").datos_estructurados;
      data.nacimiento_multiple = { dias: 10, unidad: "corridos", condicion: "Por cada alumbramiento posterior al primero" };
    },
    (docs: any) => { docs.docente.find((record: any) => String(record.articulo) === "27").datos_estructurados.nacimiento_prematuro.condicion = "No requiere supervivencia del niño"; },
    (docs: any) => { docs.docente.find((record: any) => String(record.articulo) === "27").datos_estructurados.goce_haberes = false; },
  ];
  for (const mutate of mutations) {
    const docs = { docente: structuredClone(licenseV111Real), paternity: structuredClone(paternityV111Real) };
    mutate(docs);
    const result = await runWithStructuredV111(question, { ...docs,
      answer: "No se puede validar una comparación local si los datos estructurados contradicen el contenido documental." });
    assert.equal(result.groqCalls, 1, "el contenido en conflicto debe salir del comparador local y seguir el flujo híbrido");
    assert.notEqual(result.result.tipo, "respuesta_local");
    assert.doesNotMatch(result.result.respuesta, /Comparación documental estructurada/);
  }
});

test("v3.5: el comparador requiere intención explícita y no presenta como completa una asociación incompleta", async () => {
  const notAComparison = await runWithStructuredV111("¿Qué hay entre maternidad y paternidad?");
  assert.equal(notAComparison.groqCalls, 1);
  assert.doesNotMatch(notAComparison.result.respuesta, /Comparación documental estructurada/);
  const attributeQuestion = await runWithStructuredV111("¿Qué plazos se documentan para maternidad y paternidad?");
  assert.doesNotMatch(attributeQuestion.result.respuesta, /Comparación documental estructurada/);
  const incomplete = await runWithStructuredV111("Compara maternidad del artículo 27 del Decreto 1092/2015, paternidad del artículo 57 del Decreto 1875/1994 y adopción del artículo 29 del Decreto 1092/2015.");
  assert.doesNotMatch(incomplete.result.respuesta, /Comparación documental estructurada/);
  assert.match(incomplete.result.respuesta, /29|adopci[oó]n|alternativas|no contiene/i);
});

test("v3.5: el plazo debe corresponder al supuesto y la unidad explícitos en la fuente", async () => {
  const question = "Compara la licencia por maternidad del artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 1875/1994, modificado por el Decreto 153/2019.";
  const cases = [
    { name: "paternidad ordinaria intercambiada", mutate: (docs: any) => { docs.paternity.find((record: any) => String(record.articulo) === "57").datos_estructurados.plazo_ordinario.dias = 15; } },
    { name: "paternidad prematura intercambiada", mutate: (docs: any) => { docs.paternity.find((record: any) => String(record.articulo) === "57").datos_estructurados.nacimiento_prematuro.dias = 10; } },
    { name: "paternidad múltiple intercambiada", mutate: (docs: any) => { docs.paternity.find((record: any) => String(record.articulo) === "57").datos_estructurados.nacimiento_multiple.dias = 10; } },
    { name: "unidad no explicitada", mutate: (docs: any) => {
      const record = docs.paternity.find((item: any) => String(item.articulo) === "57");
      record.contenido = record.contenido.replace("10 días hábiles", "10 días");
    } },
  ];
  for (const current of cases) {
    const docs = { docente: structuredClone(licenseV111Real), paternity: structuredClone(paternityV111Real) };
    current.mutate(docs);
    const result = await runWithStructuredV111(question, { ...docs,
      answer: "Los datos estructurados cuestionados no deben aceptarse como hechos normativos verificados." });
    assert.equal(result.groqCalls, 1, `${current.name}: debe conservar la ruta híbrida`);
    assert.notEqual(result.result.tipo, "respuesta_local", current.name);
    assert.match(result.prompt, /Síntesis documental: al agente varón/,
      `${current.name}: el proveedor debe recibir el contenido real de la fuente para poder responder con cautela`);
    assert.doesNotMatch(result.prompt, /plazo_ordinario|nacimiento_prematuro:|nacimiento_multiple:|nacimiento_debil_congenito:/,
      `${current.name}: la metadata rechazada no debe enviarse a Groq como hecho documental`);
  }
  const validSharedTerms = await runWithStructuredV111("Compara maternidad y paternidad por nacimiento prematuro, múltiple y débil congénito.");
  assert.equal(validSharedTerms.groqCalls, 0);
  assert.match(validSharedTerms.result.respuesta, /Nacimiento prematuro[\s\S]*15 días hábiles/);
  assert.match(validSharedTerms.result.respuesta, /Nacimiento múltiple[\s\S]*15 días hábiles/);
  assert.match(validSharedTerms.result.respuesta, /Nacimiento débil congénito[\s\S]*15 días hábiles/);
});

test("v3.5: una comparación temática de tres licencias no responde solo las dos estructuradas", async () => {
  const questions = [
    "Compara las licencias por maternidad, paternidad y matrimonio.",
    "Compara maternidad, paternidad y atención del grupo familiar.",
  ];
  for (const question of questions) {
    const comparison = await runWithStructuredV111(question,
      { answer: "La consulta incluye una licencia sin metadata estructurada comparable." });
    assert.equal(comparison.groqCalls, 1, question);
    assert.notEqual(comparison.result.tipo, "respuesta_local", question);
    assert.doesNotMatch(comparison.result.respuesta, /Comparación documental estructurada/, question);
  }
});

test("v3.5: no atribuye paternidad al Decreto 153/2019 ni al artículo 56", async () => {
  const wrongModifierArticle = await runWithStructuredV111("Compara el artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 57 del Decreto 153/2019.");
  assert.equal(wrongModifierArticle.groqCalls, 0);
  assert.doesNotMatch(wrongModifierArticle.result.respuesta, /Comparación documental estructurada|10 días hábiles/);
  assert.match(wrongModifierArticle.result.respuesta, /Decreto 153\/2019.*no contiene.*artículo.*57/i);
  const wrongPaternityArticle = await runWithStructuredV111("Compara el artículo 27 del Decreto 1092/2015 con la licencia por paternidad del artículo 56 del Decreto 1875/1994.");
  assert.equal(wrongPaternityArticle.groqCalls, 0);
  assert.doesNotMatch(wrongPaternityArticle.result.respuesta, /Comparación documental estructurada|10 días hábiles/);
  assert.match(wrongPaternityArticle.result.respuesta, /artículo\/s solicitado\/s: 56/i);
});

test("v3.5: el comparador reutilizable procesa otras estructuras derivadas de registros reales", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://generic-structured", activo: true }];
  const result = await runWithSources("Compara la licencia anual y la licencia por matrimonio del régimen docente.", sources,
    { "mock://generic-structured": genericStructuredComparisonFixture }, "No debe consultarse Groq si la estructura es suficiente.");
  assert.equal(result.generated, false);
  assert.equal(result.result.tipo, "respuesta_local");
  assert.equal(result.result.articulos.length, 2);
  assert.match(result.result.respuesta, /35 días corridos/);
  assert.match(result.result.respuesta, /15 días corridos/);
  assert.match(result.result.respuesta, /licencia anual ordinaria/i);
  assert.match(result.result.respuesta, /matrimonio/i);
});

test("v3.5: una modificación de datos_estructurados invalida la respuesta cacheada", async () => {
  const sources = [
    { id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://regimen-v111", activo: true },
    { id: "licencias_generales_decreto_1875_1994_modificado_153_2019", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1875/1994 – artículos 36 y 57 modificados por Decreto Acuerdo Nº 153/2019", url: "mock://paternidad-v111", activo: true },
  ];
  const manifest = { version: "1.11.0", fuentes: sources };
  let docente = structuredClone(licenseV111Real);
  const paternity = structuredClone(paternityV111Real);
  const fetchJson = async (url: string) => url === "mock://manifest" ? manifest
    : url === "mock://regimen-v111" ? docente : url === "mock://paternidad-v111" ? paternity : [];
  const question = "Compara el artículo 27 del Decreto 1092/2015 con el artículo 57 del Decreto 1875/1994 modificado por el Decreto 153/2019.";
  now += 6 * 60_000;
  setWorkflowTestDependencies({ now: () => now, fetchJson, groqClient: mockClient });
  const first = await runGroqWorkflow({ pregunta: question, dominio: "licencias" });
  assert.match(first.respuesta, /Octavo mes de embarazo/);
  const calls = requests.length;
  now += 6 * 60_000;
  docente = structuredClone(licenseV111Real);
  docente.find((record: any) => Number(record.articulo) === 27).datos_estructurados.inicio = "Desde el octavo mes de embarazo";
  updateWorkflowTestDependencies({ now: () => now, fetchJson });
  const second = await runGroqWorkflow({ pregunta: question, dominio: "licencias" });
  assert.equal(requests.length, calls);
  assert.match(second.respuesta, /Desde el octavo mes de embarazo/);
});

test("RAG v3.3 final: selección múltiple del artículo 45 reconcilia evidencia sin otra llamada", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://articulo45-multiple", activo: true }];
  const question = examQuestions.find((item: any) => item.id === 6).question;
  const answer = "A) La licencia común permite seis (6) meses sin haberes dentro del decenio. B) La opción contempla tres meses sin haberes por asuntos personales. C) La opción contempla dos meses sin haberes. Selecciono A, B y C.";
  const before = requests.length;
  const original = await runWithSources(question, sources, { "mock://articulo45-multiple": licenseParticularsReal }, answer);
  assert.equal(original.generated, true); assert.equal(requests.length, before + 1);
  assert.match(original.prompt, /Artículo\/s: 45/);
  assert.match(original.result.respuesta, /C\) La licencia común permite seis/);
  assert.match(original.result.respuesta, /A\) La opción contempla tres meses/);
  assert.match(original.result.respuesta, /B\) La opción contempla dos meses/);
  const optionMatches = Array.from(original.result.respuesta.matchAll(/(?:^|\s)([A-E])\)/g), (match: any) => match[1]);
  assert.deepEqual(Array.from(new Set(optionMatches)).sort(), ["A", "B", "C"]);

  const markers = Array.from(question.matchAll(/(?:^|\s)([A-E])\.\s/g)) as RegExpMatchArray[];
  const optionRows = markers.map((marker, index) => ({
    label: marker[1], text: question.slice((marker.index || 0) + marker[0].length, index + 1 < markers.length ? markers[index + 1].index || question.length : question.length).trim(),
  }));
  const firstOptionIndex = markers[0].index || 0;
  const reorderedQuestion = `${question.slice(0, firstOptionIndex)} ${["C", "A", "B", "D", "E"].map((label) => {
    const option = optionRows.find((row) => row.label === label)!;
    return `${label}. ${option.text}`;
  }).join(" ")}`;
  const beforeReordered = requests.length;
  const reordered = await runWithSources(reorderedQuestion, sources, { "mock://articulo45-multiple": licenseParticularsReal }, answer);
  assert.equal(reordered.generated, true); assert.equal(requests.length, beforeReordered + 1);
  assert.match(reordered.result.respuesta, /C\) La licencia común permite seis/);
  assert.match(reordered.result.respuesta, /A\) La opción contempla tres meses/);
  assert.match(reordered.result.respuesta, /B\) La opción contempla dos meses/);
});

test("v3.3 error 6: comparación multinormativa conserva cada asociación y el orden invertido", async () => {
  const docs = { estatuto_docente_provincial: estatutoRegression, movilidad_docente_decreto_533: decreto533 };
  const forward = await runWithCurrentManifest("Compara el articulo 6 de la Ley Provincial 3122 con el articulo 5 del Decreto 533/2021.", docs, "La Ley Provincial 3122, artículo 6 establece derechos; el Decreto Acuerdo 533/2021, artículo 5 dispone condiciones de traslado.");
  assert.match(forward.prompt, /Artículo\/s: 6/); assert.match(forward.prompt, /Artículo\/s: Decreto Artículo 5/);
  assert.match(forward.prompt, /Ley Nº 3122/); assert.match(forward.prompt, /Decreto Acuerdo N\.º 533\/2021/);
  assert.doesNotMatch(forward.prompt, /Artículo\/s: 1(?:\D|$)/); assert.equal(forward.result.tipo, "respuesta_ia");
  const reverse = await runWithCurrentManifest("Compara el artículo 5 del Decreto 533/2021 con el artículo 6 de la Ley Provincial 3122.", docs, "El artículo 5 del Decreto Acuerdo 533/2021 y el artículo 6 de la Ley Provincial 3122 regulan materias diferentes.");
  assert.match(reverse.prompt, /Artículo\/s: 6/); assert.match(reverse.prompt, /Artículo\/s: Decreto Artículo 5/);
  assert.match(reverse.result.respuesta, /artículo 5 del Decreto Acuerdo 533\/2021.*artículo 6 de la Ley Provincial 3122/i);
  const sameArticleNumber = await runWithCurrentManifest("Compara el artículo 6 de la Ley Provincial 3122 con el artículo 6 del Decreto 533/2021.", docs,
    "El artículo 6 de la Ley Provincial 3122 regula derechos docentes; el artículo 6 del Decreto Acuerdo 533/2021 regula el cambio de suplente a interino.");
  assert.match(sameArticleNumber.prompt, /Ley Nº 3122[\s\S]*Artículo\/s: 6/);
  assert.match(sameArticleNumber.prompt, /Decreto Acuerdo N\.º 533\/2021[\s\S]*Artículo\/s: Decreto Artículo 6/);
  const sameNormSeveralArticles = await runWithCurrentManifest("Compara los artículos 5 y 6 del Decreto 533/2021.", docs,
    "El artículo 5 establece las condiciones de traslado y el artículo 6 el cambio de suplente a interino.");
  assert.match(sameNormSeveralArticles.prompt, /Artículo\/s: Decreto Artículo 5/);
  assert.match(sameNormSeveralArticles.prompt, /Artículo\/s: Decreto Artículo 6/);
  const inactive = await runWithCurrentManifest("Compara el artículo 6 de la Ley Provincial 3122 con el artículo 1 de la Ley Provincial 5381.", docs, "no debe llamarse");
  assert.equal(inactive.generated, false); assert.match(inactive.result.respuesta, /Ley Provincial 5381.*inactiva/i);
});

test("v3.3: autoridades y texto del artículo 46 siguen la tabla documental vigente", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-autoridades-v110", activo: true }];
  for (const article of ["49", "50"]) {
    const answer = await runWithSources(`¿Quién otorga la licencia del artículo ${article} y quién interviene?`, sources,
      { "mock://licencias-autoridades-v110": licenseAuthoritiesReal }, "no debe llamarse");
    assert.equal(answer.generated, false); assert.match(answer.result.respuesta, /Director Unidad Escolar/);
    assert.match(answer.result.respuesta, /Secretario de Unidad Escolar/);
  }
  const companion = await runWithSources("¿Cuál es el texto completo del artículo 46 sobre licencia para acompañar al cónyuge por misión oficial?", sources,
    { "mock://licencias-autoridades-v110": licenseAuthoritiesReal }, "no debe llamarse");
  assert.equal(companion.generated, false); assert.match(companion.result.respuesta, /misión oficial en el extranjero/);
  assert.doesNotMatch(companion.result.respuesta, /fallecimiento|vínculo del pariente/);
});

test("v3.3: comparación con fuente normativa no disponible no se presenta como completa", async () => {
  const docs = { estatuto_docente_provincial: estatutoRegression };
  const outcome = await runWithCurrentManifest("Compara el artículo 6 de la Ley Provincial 3122 con el artículo 5 del Decreto 533/2021.", docs, "no debe llamarse", ["movilidad_docente_decreto_533"]);
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /Decreto 533\/2021.*fuente está activa, pero no pudo descargarse temporalmente/is);
  assert.doesNotMatch(outcome.result.respuesta, /comparación completa/i);
});

test("Caso 30: regresión de consultas generales e información sin respaldo", async () => {
  const fuentes = [{ id: "consultas_generales_sidca", dominio: "general", referencia: "Consultas generales SiDCa", url: "mock://consultas-generales", activo: true }];
  const payloads = { "mock://consultas-generales": consultasGenerales };
  const affiliation = await runWithSources("¿Cómo me afilio al sindicato?", fuentes, payloads, "La afiliación se realiza presentando la documentación requerida en la sede correspondiente o por los canales habilitados por el sindicato.");
  assert.equal(affiliation.result.dominio,"general"); assert.match(affiliation.prompt,/¿Cómo me afilio al sindicato\?/); assert.match(affiliation.prompt,/canales habilitados por el sindicato/); assert.match(affiliation.result.respuesta,/canales habilitados/);
  const greeting = await runWithSources("Hola, ¿cómo me afilio al sindicato?", fuentes, payloads, "La afiliación se realiza presentando la documentación requerida en la sede correspondiente o por los canales habilitados por el sindicato.");
  assert.equal(greeting.result.dominio,"general"); assert.match(greeting.prompt,/documentación requerida/); assert.match(greeting.result.respuesta,/canales habilitados/);
  const standaloneGreeting = await runWithSources("Hola", fuentes, payloads, "This answer must not be requested from the model.");
  assert.equal(standaloneGreeting.result.dominio,"general"); assert.equal(standaloneGreeting.result.respuesta,"¡Hola! ¿En qué puedo ayudarte?"); assert.equal(standaloneGreeting.generated,false); assert.equal(standaloneGreeting.fetched.length,0);
  const schedule = await runWithSources("¿Cuál es el horario de atención del sindicato?", fuentes, payloads, "El horario puede variar según la sede; conviene verificarlo por los medios oficiales antes de asistir.");
  assert.equal(schedule.result.dominio,"general"); assert.match(schedule.prompt,/horario de atención/); assert.doesNotMatch(schedule.result.respuesta,/\b(?:08|09|10|11|12|13|14|15|16|17|18):\d{2}\b/);
  const unsupported = await runWithSources("¿Qué dispone la Ley 9999 sobre el régimen docente?", fuentes, payloads, "No hay respaldo para esa norma.");
  assert.equal(unsupported.result.dominio,"general"); assert.equal(unsupported.generated,false); assert.match(unsupported.result.respuesta,/Ley 9999: no está incorporada al manifiesto/i); assert.doesNotMatch(unsupported.result.respuesta,/artículo\s+\d|dispone|establece/i);
});

test("v3: razones particulares (52) y asuntos particulares (45) se resuelven desde sus textos reales", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-v3", activo: true }];
  const reasons = await runWithSources("¿Cuántos días de licencia por razones particulares tiene un docente?", fuentes, { "mock://licencias-v3": licenseParticulars }, "no debe llamarse");
  assert.equal(reasons.generated, false); assert.match(reasons.result.respuesta, /ART[IÍ]CULO 52/i); assert.match(reasons.result.respuesta, /DOS \(2\) días de inasistencias al mes/); assert.match(reasons.result.respuesta, /CINCO \(5\) días hábiles al año/); assert.doesNotMatch(reasons.result.respuesta, /seis \(6\) meses/);
  const affairs = await runWithSources("¿Qué condiciones tiene la licencia por asuntos particulares?", fuentes, { "mock://licencias-v3": licenseParticulars }, "no debe llamarse");
  assert.equal(affairs.generated, false); assert.match(affairs.result.respuesta, /ART[IÍ]CULO 45/i); assert.match(affairs.result.respuesta, /seis \(6\) meses dentro de cada decenio/); assert.match(affairs.result.respuesta, /QUINCE \(15\) días/); assert.doesNotMatch(affairs.result.respuesta, /CINCO \(5\) días hábiles al año/);
  const ambiguous = await runGroqWorkflow({ pregunta: "¿Cuántos días de licencia particular tiene un docente?" });
  assert.equal(ambiguous.tipo, "aclaracion"); assert.match(ambiguous.respuesta, /artículo 52.*artículo 45/i);
});

test("v3 auditoría: comparación de razones y asuntos particulares conserva ambos artículos", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-particulares-comparison", activo: true }];
  const outcome = await runWithSources("Compará las licencias por razones particulares y asuntos particulares", fuentes, { "mock://licencias-particulares-comparison": licenseParticulars }, "Las dos licencias tienen condiciones diferentes según los artículos citados.");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /ART[IÍ]CULO 45/); assert.match(outcome.result.respuesta, /ART[IÍ]CULO 52/);
  assert.match(outcome.result.respuesta, /anticipación mínima de QUINCE \(15\) días/); assert.match(outcome.result.respuesta, /docentes por horas cátedra/);
  assert.equal(outcome.result.dominio, "licencias");
});

test("operativo v3.1: la comparación local de artículos 45 y 52 conserva condiciones sin atribuciones", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-particulares-real", activo: true }];
  const outcome = await runWithSources("¿Qué diferencias existen entre licencia por razones particulares y licencia por asuntos particulares?", fuentes, { "mock://licencias-particulares-real": licenseParticularsReal }, "No debe consultarse Groq para esta comparación documental.");
  assert.equal(outcome.generated, false);
  assert.match(outcome.result.respuesta, /ART[IÍ]CULO 45/); assert.match(outcome.result.respuesta, /ART[IÍ]CULO 52/);
  assert.match(outcome.result.respuesta, /a\) Común:[\s\S]*DOS \(2\) años de antigüedad ininterrumpida/);
  assert.match(outcome.result.respuesta, /en este caso, en el período inmediato anterior/);
  assert.match(outcome.result.respuesta, /anticipación mínima de QUINCE \(15\) días/);
  assert.match(outcome.result.respuesta, /con veinticuatro \(24\) horas de anticipación,[\s\S]*con goce de haberes/);
  assert.match(outcome.result.respuesta, /docentes por horas cátedra[\s\S]*equivalentes al número de horas cátedras semanal/);
  assert.doesNotMatch(outcome.result.respuesta, /licencia común (?:se concede|es|tiene) con goce/i);
});

test("operativo v3.1: artículo 52 literal excluye el encabezado de la sección siguiente", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Régimen de Licencias Docentes", url: "mock://licencia-52-real", activo: true }];
  const outcome = await runWithSources("Dame el texto literal del artículo 52 del régimen de licencias docentes", fuentes, { "mock://licencia-52-real": licenseParticularsReal }, "No debe consultarse Groq para texto literal.");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /con goce de haberes/);
  assert.match(outcome.result.respuesta, /horas anuales de inasistencias equivalentes al número de horas cátedras semanal/);
  assert.doesNotMatch(outcome.result.respuesta, /SUPERPOSICIÓN DE HORARIOS/);
});

test("auditoría final RAG v3.1: artículo literal conserva una línea normativa final en mayúsculas", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencia-upper-final", activo: true }];
  const document = structuredClone(licenseParticularsReal);
  const article = document.find((item: any) => String(item.articulo).includes("52"));
  assert.ok(article);
  const normativeFinalLine = "Los docentes por horas cátedra podrán solicitar hasta un máximo de horas anuales de inasistencias equivalentes al número de horas cátedras semanal del cargo de que se trate.";
  article.contenido = `${article.contenido.replace(/\n_{5,}\s*SUPERPOSICI[ÓO]N DE HORARIOS[\s\S]*$/i, "").trimEnd()}\n${normativeFinalLine.toUpperCase()}`;
  const outcome = await runWithSources("Dame el texto literal del artículo 52 del régimen de licencias docentes", fuente, { "mock://licencia-upper-final": document }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, new RegExp(normativeFinalLine.toUpperCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
});

test("operativo v3.1: Decreto 533/2021 conserva el primer suplente sin agregar trámites", async () => {
  const fuentes = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://movilidad-first-substitute", activo: true }];
  const outcome = await runWithSources("¿A quién corresponde el cambio automático de situación de revista según el Decreto Acuerdo 533/2021?", fuentes, { "mock://movilidad-first-substitute": decreto533 }, "No debe consultarse Groq para esta regla documentada.");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /primer docente suplente/);
  assert.match(outcome.result.respuesta, /cuando se produzca la baja del interino o titular suplido/);
  assert.doesNotMatch(outcome.result.respuesta, /presentar un trámite|iniciar una solicitud|requisito adicional/i);
});

test("auditoría final RAG v3.1: pregunta operativa exacta del artículo 6 del Decreto 533 se resuelve localmente", async () => {
  const fuentes = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-exact-art6", activo: true }];
  const before = requests.length;
  const outcome = await runWithSources("¿Qué establece el artículo 6 del Decreto 533/2021?", fuentes, { "mock://mobility-exact-art6": decreto533 }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.equal(requests.length, before);
  assert.match(outcome.result.respuesta, /primer docente suplente/);
  assert.match(outcome.result.respuesta, /cuando se produzca la baja del interino o titular suplido/);
  assert.doesNotMatch(outcome.result.respuesta, /presentar un trámite|iniciar una solicitud|requisito adicional/i);
});

test("v3.6: un artículo distinto del artículo 6 también se transcribe por coincidencia documental exacta", async () => {
  const fuentes = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-non-art6", activo: true }];
  const outcome = await runWithSources("¿Qué establece el artículo 5 del Decreto 533/2021?", fuentes, { "mock://mobility-non-art6": decreto533 }, "La respuesta del artículo 5 no debe sustituirse por el artículo 6.");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /ART[IÍ]CULO 5/); assert.doesNotMatch(outcome.result.respuesta, /primer docente suplente/);
});

test("auditoría final RAG v3.1: artículo 6 de otra norma no activa la regla del Decreto 533", async () => {
  const fuentes = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-other-norm", activo: true }];
  const outcome = await runWithSources("¿Qué establece el artículo 6 de la Ley Provincial 5381?", fuentes, { "mock://mobility-other-norm": decreto533 }, "No hay respaldo para esa norma.");
  assert.equal(outcome.generated, false); assert.doesNotMatch(outcome.result.respuesta, /primer docente suplente|baja del interino o titular suplido/);
});

test("v3 auditoría: artículos 16 y 17 se recuperan juntos sin agregar el artículo 20", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://licencias-16-17", activo: true }];
  const outcome = await runWithSources("¿Qué disponen conjuntamente los artículos 16 y 17 del régimen de licencias?", fuentes, { "mock://licencias-16-17": licenciaRegression }, "Los artículos regulan afecciones comunes y la derivación a junta médica.");
  assert.equal(outcome.generated, true); assert.match(outcome.prompt, /ART[IÍ]CULO 16/); assert.match(outcome.prompt, /ART[IÍ]CULO 17/); assert.doesNotMatch(outcome.prompt, /ART[IÍ]CULO 20/);
});

test("v3 auditoría: artículos 20, 21 y 22 conservan las condiciones complementarias", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://licencias-20-22", activo: true }];
  const outcome = await runWithSources("Explicá los artículos 20, 21 y 22 sobre licencia por largo tratamiento", fuentes, { "mock://licencias-20-22": licenciaRegression }, "Los artículos establecen duración, cómputo y condiciones para una nueva licencia.");
  assert.equal(outcome.generated, true); for (const article of [20, 21, 22]) assert.match(outcome.prompt, new RegExp(`ART[IÍ]CULO ${article}`));
  assert.match(outcome.prompt, /cinco \(5\) años/); assert.match(outcome.prompt, /tres \(3\) años/);
});

test("v3 auditoría: una norma explícita ajena no hereda artículos inferidos de licencias", async () => {
  const fuentes = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://licencias-explicit-mismatch", activo: true }];
  const outcome = await runWithSources("¿Qué establece la Ley Provincial 5381, artículo 52, sobre razones particulares?", fuentes, { "mock://licencias-explicit-mismatch": licenseParticulars }, "No hay texto aplicable.");
  assert.equal(outcome.generated, false); assert.doesNotMatch(outcome.result.respuesta, /ART[IÍ]CULO 52/); assert.doesNotMatch(outcome.result.respuesta, /DOS \(2\) días/);
});

test("v3.6: artículos 16, 22 y 48 se transcriben desde el documento activo sin consultar Groq", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://licencias-v36-literal", activo: true }];
  const cases = [
    ["Transcribe el artículo 16 del Decreto Acuerdo 1092/2015", "16"],
    ["Transcribí el artículo 48 del Decreto 1092/2015", "48"],
    ["Transcribe el artículo 22 del Decreto Acuerdo 1092/2015 sobre renovación de licencia por largo tratamiento", "22"],
    ["Copiame el texto del artículo 22 del Decreto 1092/2015", "22"],
    ["MOSTRAME el artículo 22 del Decreto 1092/2015", "22"],
    ["¿Qué dispone el artículo 22 del Decreto 1092/2015?", "22"],
    ["Dame el texto completo del artículo 22 del Decreto 1092/2015", "22"],
    ["Transcripción del artículo 22 del Decreto 1092/2015", "22"],
    ["Qué establece el artículo 22 del Decreto 1092/2015", "22"],
    ["Qué dice el artículo 22 del Decreto 1092/2015", "22"],
  ];
  for (const [question, article] of cases) {
    const before = requests.length;
    const outcome = await runWithSources(question, fuente, { "mock://licencias-v36-literal": licenseV111Real }, "Groq no debe recibir transcripciones normativas directas.");
    assert.equal(outcome.generated, false, question); assert.equal(requests.length, before, question);
    assert.equal(outcome.result.ok, true); assert.equal(outcome.result.origen, "local_rag");
    assert.match(outcome.result.respuesta, new RegExp(`ART[IÍ]CULO ${article}`));
    const original = licenseV111Real.find((item: any) => String(item.articulo).match(/\d+/)?.[0] === article);
    assert.ok(original, `fixture real del artículo ${article}`);
    const articleBody = original.contenido.split(/\n_{5,}/)[0].trim();
    assert.ok(outcome.result.respuesta.includes(articleBody));
  }
});

test("v3.6: una referencia normativa explícita resuelve un artículo de otra fuente activa", async () => {
  const fuente = [{ id: "estatuto_docente_ley_3122", dominio: "estatuto", referencia: "Ley Provincial 3122 – Estatuto Docente", url: "mock://ley-3122-v36", activo: true }];
  const outcome = await runWithSources("Transcribime el artículo 6 de la Ley Provincial 3122", fuente,
    { "mock://ley-3122-v36": estatutoRegression }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.equal(outcome.result.origen, "local_rag");
  assert.match(outcome.result.respuesta, /ART[IÍ]CULO 6/); assert.match(outcome.result.respuesta, /Ley Provincial 3122/);
});

test("v3.6: una transcripción sin norma con artículos homónimos solicita aclaración", async () => {
  const fuentes = [
    { id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://ambiguedad-v36-decreto", activo: true },
    { id: "estatuto_docente_ley_3122", dominio: "estatuto", referencia: "Ley Provincial 3122 – Estatuto Docente", url: "mock://ambiguedad-v36-ley", activo: true },
  ];
  const outcome = await runWithSources("Transcribe el artículo 6", fuentes,
    { "mock://ambiguedad-v36-decreto": decreto533, "mock://ambiguedad-v36-ley": estatutoRegression }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.equal(outcome.result.tipo, "aclaracion");
  assert.match(outcome.result.respuesta, /varias normas documentales con artículos de igual numeración/i);
});

test("v3.6: texto agrupado aísla el artículo solicitado y excluye los contiguos", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://articulos-agrupados-v36", activo: true }];
  const grouped = [{ articulo: 21, contenido: "[ARTÍCULO 20°] TEXTO PREVIO AJENO.\n\n[ARTÍCULO 21°]\nTEXTO ÍNTEGRO SOLICITADO.\n\n[ARTÍCULO 22°] TEXTO POSTERIOR AJENO." }];
  const outcome = await runWithSources("Dame el texto literal del artículo 21 del Decreto 1092/2015", fuente,
    { "mock://articulos-agrupados-v36": grouped }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.match(outcome.result.respuesta, /TEXTO ÍNTEGRO SOLICITADO/);
  assert.doesNotMatch(outcome.result.respuesta, /TEXTO PREVIO AJENO|TEXTO POSTERIOR AJENO/);
});

test("v3.6: referencias internas se recuperan como artículos independientes solo para consultas interpretativas", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://licencias-xref-v36", activo: true }];
  const outcome = await runWithSources("Explicá qué condición aplica cuando el docente se reintegra según el artículo 22 del Decreto 1092/2015", fuente,
    { "mock://licencias-xref-v36": licenseV111Real }, "El artículo 22 indica que, agotado el término máximo del artículo 20, deben transcurrir cinco años para una nueva licencia.");
  assert.equal(outcome.generated, true); assert.match(outcome.prompt, /ART[IÍ]CULO 22/); assert.match(outcome.prompt, /ART[IÍ]CULO 20/);
  assert.equal((outcome.prompt.match(/Artículo\/s: 20/g) || []).length, 1, "el artículo cruzado independiente no debe duplicarse en el contexto");
  assert.match(outcome.result.respuesta, /cinco años/);
});

test("v3.6: una referencia cruzada no respalda una afirmación separada si su artículo falta del corpus", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://licencias-xref-no-target-v36", activo: true }];
  const only22 = licenseV111Real.filter((item: any) => String(item.articulo) === "22");
  const outcome = await runWithSources("Explicá qué condición aplica cuando el docente se reintegra según el artículo 22 del Decreto 1092/2015", fuente,
    { "mock://licencias-xref-no-target-v36": only22 }, "El artículo 20 establece un plazo general de 36 meses.");
  assert.equal(outcome.generated, true); assert.equal(outcome.result.origen, "local_rag_fallback");
  assert.doesNotMatch(outcome.result.respuesta, /36 meses/); assert.equal(outcome.result.error, "unsupported_normative_citation_rejected");
});

test("v3.6: una afirmación numérica falsa del artículo interno se rechaza aunque ese artículo esté disponible", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://licencias-xref-false-claim-v36", activo: true }];
  const outcome = await runWithSources("Explicá qué condición aplica cuando el docente se reintegra según el artículo 22 del Decreto 1092/2015", fuente,
    { "mock://licencias-xref-false-claim-v36": licenseV111Real }, "El artículo 20 del Decreto 1092/2015 establece un plazo de 36 meses.");
  assert.equal(outcome.generated, true); assert.match(outcome.prompt, /ART[IÍ]CULO 20/);
  assert.equal(outcome.result.origen, "local_rag_fallback"); assert.equal(outcome.result.error, "unsupported_normative_citation_rejected");
  assert.doesNotMatch(outcome.result.respuesta, /36 meses/);
});

test("v3.6: una pregunta sobre aplicación al caso no se convierte en transcripción literal", async () => {
  const fuente = [{ id: "estatuto_docente_ley_3122", dominio: "estatuto", referencia: "Ley Provincial 3122", url: "mock://interpretacion-v36", activo: true }];
  const before = requests.length;
  const outcome = await runWithSources("¿Qué efectos tiene para mi caso el artículo 6 de la Ley Provincial 3122?", fuente,
    { "mock://interpretacion-v36": estatutoRegression }, "El artículo 6 reconoce estabilidad en el cargo y remuneración justa.");
  assert.equal(outcome.generated, true); assert.equal(requests.length, before + 1);
  assert.equal(outcome.result.origen, "groq_rag"); assert.match(outcome.prompt, /ART[IÍ]CULO 6/);
});

test("v3.6 complementaria: cantidades de licencias se validan por norma, artículo, unidad y condición", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://v36-cantidades-contextuales", activo: true }];
  const pregunta22 = "Explicá las condiciones para una nueva licencia al agotarse el plazo máximo del artículo 22 del Decreto 1092/2015";
  const answerCases = [
    "El artículo 22 del Decreto 1092/2015 establece que la renovación procede después de tres (3) años tras agotarse el plazo máximo.",
    "El artículo 22 del Decreto 1092/2015 establece que la renovación procede después de cinco meses tras agotarse el plazo máximo.",
    "El artículo 22 del Decreto 1092/2015 establece que la renovación procede después de treinta años tras agotarse el plazo máximo.",
    "El artículo 20 del Decreto 1092/2015 establece un plazo de treinta y seis meses.",
    "El artículo 22 del Decreto 1092/2015 establece tres años tras agotarse el plazo máximo. La licencia discontinua puede renovarse después de cinco años sin uso.",
    "El artículo 22 del Decreto 1092/2015 establece tres años con uso entre períodos discontinuos.",
    "El artículo 22 del Decreto 1092/2015 establece el plazo de cinco años. La nueva licencia procede a los tres años de agotado el término máximo.",
    "El artículo 20 del Decreto 1092/2015 establece que deben transcurrir cinco años después del reintegro para pedir una nueva licencia.",
    "El artículo 22 del Decreto 1092/2015 establece que deben transcurrir cinco años para una nueva licencia, mientras que el artículo 20 del Decreto 1092/2015 establece cinco años tras el reintegro.",
  ];
  for (const answer of answerCases) {
    const before = requests.length;
    const outcome = await runWithSources(pregunta22, fuente, { "mock://v36-cantidades-contextuales": licenseV111Real }, answer);
    assert.equal(requests.length, before + 1, answer);
    assert.equal(outcome.result.error, "unsupported_normative_citation_rejected", answer);
    assert.doesNotMatch(outcome.result.respuesta, /tres \(3\) años tras agotarse el plazo máximo|cinco meses|treinta años|treinta y seis meses/i);
  }

  const valid = await runWithSources(pregunta22, fuente, { "mock://v36-cantidades-contextuales": licenseV111Real },
    "El artículo 22 del Decreto 1092/2015 dispone que, agotado el término máximo, deben transcurrir cinco años para una nueva licencia. Para períodos discontinuos, deben pasar tres años sin uso entre períodos.");
  assert.equal(valid.result.tipo, "respuesta_ia", valid.result.error || valid.result.respuesta);
  assert.equal(valid.result.origen, "groq_rag");
});

test("v3.6 complementaria: una cantidad del caso del usuario no se confunde con el plazo normativo", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015", url: "mock://v36-caso-cantidad", activo: true }];
  const pregunta = "¿Qué establece el artículo 22 del Decreto 1092/2015 si ya utilicé toda mi licencia y me reincorporé hace dos años?";
  const answer = "El artículo 22 del Decreto 1092/2015 indica que, agotado el término máximo, deben transcurrir cinco años para una nueva licencia. En tu caso, mencionás que pasaron dos años desde la reincorporación; ese lapso es menor al requerido por la norma.";
  const outcome = await runWithSources(pregunta, fuente, { "mock://v36-caso-cantidad": licenseV111Real }, answer);
  assert.equal(outcome.generated, true); assert.equal(outcome.result.origen, "groq_rag");
  assert.doesNotMatch(outcome.result.respuesta, /^Decreto Acuerdo.*\n\n\[ART[IÍ]CULO 22/s);
});

test("v3.6 complementaria: una referencia normativa parcial con mismo número y distinto año aclara", async () => {
  const sources = [
    { id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://v36-year-2021", activo: true },
    { id: "movilidad_docente_decreto_533_otro", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2019 Catamarca", url: "mock://v36-year-2019", activo: true },
  ];
  const alternateYear = structuredClone(decreto533).map((item: any) => ({ ...item,
    documento: String(item.documento || "").replace(/533\/2021/g, "533/2019"),
    fuente: String(item.fuente || "").replace(/533\/2021/g, "533/2019"),
  }));
  const outcome = await runWithSources("Transcribe el artículo 6 del Decreto 533", sources,
    { "mock://v36-year-2021": decreto533, "mock://v36-year-2019": alternateYear }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.equal(outcome.result.tipo, "aclaracion");
  assert.match(outcome.result.respuesta, /533\/2021/); assert.match(outcome.result.respuesta, /533\/2019/);
});

test("v3.6 complementaria: el fetch cruzado no agrega un artículo marcado como histórico o truncado", async () => {
  const fuente = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url: "mock://v36-xref-controls", activo: true }];
  const article22 = licenseV111Real.find((item: any) => String(item.articulo) === "22");
  const article20 = licenseV111Real.find((item: any) => String(item.articulo) === "20");
  assert.ok(article22); assert.ok(article20);
  for (const control of [
    { actualizacion: { estado: "derogado" } },
    { control_documental: { contenido: "El artículo 20 está truncado; el texto es incompleto." } },
  ]) {
    const target = { ...structuredClone(article20), ...control };
    const outcome = await runWithSources("Explicá la condición para una nueva licencia al reintegrarse según el artículo 22 del Decreto 1092/2015", fuente,
      { "mock://v36-xref-controls": [article22, target] },
      "El artículo 22 indica que, agotado el término máximo, deben transcurrir cinco años antes de una nueva licencia.");
    assert.equal(outcome.generated, true); assert.match(outcome.prompt, /Artículo\/s: 22/);
    assert.doesNotMatch(outcome.prompt, /Artículo\/s: 20/);
    assert.equal(outcome.result.tipo, "respuesta_ia", outcome.result.error || outcome.result.respuesta);
  }
});

test("v3.6 complementaria: artículos homónimos de jurisdicciones distintas no se seleccionan arbitrariamente", async () => {
  const sources = [
    { id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://v36-jur-catamarca", activo: true },
    { id: "movilidad_docente_decreto_533_jurisdiccion", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Provincia de Jujuy", url: "mock://v36-jur-jujuy", activo: true },
  ];
  const alternateJurisdiction = structuredClone(decreto533).map((item: any) => ({ ...item,
    documento: String(item.documento || "").replace(/Catamarca/g, "Jujuy"),
    fuente: String(item.fuente || "").replace(/Catamarca/g, "Jujuy"),
    jurisdiccion: "Jujuy",
  }));
  const outcome = await runWithSources("Transcribe el artículo 6 del Decreto Acuerdo 533/2021", sources,
    { "mock://v36-jur-catamarca": decreto533, "mock://v36-jur-jujuy": alternateJurisdiction }, "No debe consultarse Groq.");
  assert.equal(outcome.generated, false); assert.equal(outcome.result.tipo, "aclaracion");
  assert.match(outcome.result.respuesta, /Catamarca/i); assert.match(outcome.result.respuesta, /Jujuy/i);
});

test("v3.7: las tres consultas interpretativas Cloud Run mantienen como principal el artículo normativo pedido", async () => {
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: "mock://v37-principal", activo: true }];
  const firstQuestion = "Que establece el articulo 22 del Decreto 1092/2015 si ya utilice toda mi licencia de largo tratamiento y me reincorpore hace dos años?";
  const firstAnswer = "El artículo 22 del Decreto Acuerdo 1092/2015 dispone que, agotado el término máximo, deben transcurrir cinco años para una nueva licencia por largo tratamiento. Como mencionás que pasaron dos años desde el reintegro, restan tres años para completar ese plazo.";
  const first = await runWithSources(firstQuestion, sources, { "mock://v37-principal": licenseV111Real }, firstAnswer);
  assert.equal(first.generated, true);
  assert.match(first.prompt, /Evidencia normativa principal solicitada[\s\S]*ART[IÍ]CULO 22/);
  assert.match(first.prompt, /Evidencia normativa complementaria[\s\S]*ART[IÍ]CULO 20/);
  assert.match(first.result.respuesta, /cinco años/);
  assert.match(first.result.respuesta, /restan tres años/);
  assert.match(first.result.respuesta, /artículo 22/i);

  const denial = await runWithSources(firstQuestion, sources, { "mock://v37-principal": licenseV111Real },
    "No dispongo del contenido del artículo 22 del Decreto 1092/2015.");
  assert.notEqual(denial.result.tipo, "respuesta_ia");
  assert.match(denial.result.respuesta, /ART[IÍ]CULO 22|Artículo 22/);
  assert.doesNotMatch(denial.result.respuesta, /no dispongo del contenido/i);

  const secondQuestion = "Explica como se recupera el plazo total de licencia por largo tratamiento cuando existen periodos discontinuos segun el articulo 22 del Decreto 1092/2015.";
  const second = await runWithSources(secondQuestion, sources, { "mock://v37-principal": licenseV111Real },
    "El artículo 21 del Decreto 1092/2015 regula el alta médica y el reintegro al servicio.");
  assert.notEqual(second.result.tipo, "respuesta_ia");
  assert.match(second.prompt, /Evidencia normativa principal solicitada[\s\S]*ART[IÍ]CULO 22/);
  assert.doesNotMatch(second.prompt, /Evidencia complementaria[\s\S]*ART[IÍ]CULO 21/);
  assert.equal(second.result.error, "unsupported_normative_citation_rejected");
  assert.doesNotMatch(second.result.respuesta, /El artículo 21 del Decreto 1092\/2015 regula/);

  const thirdQuestion = "Segun el articulo 30 del Decreto 1092/2015, si agote los quince dias de licencia remunerada por atencion familiar y mi familiar sigue necesitando cuidados, que alternativas tengo?";
  const third = await runWithSources(thirdQuestion, sources, { "mock://v37-principal": licenseV111Real },
    "El artículo 30 permite hasta 15 días corridos de licencia por año para la atención personal de un miembro del grupo familiar. Puede ampliarse hasta 45 días corridos adicionales sin goce de haberes; en casos excepcionales, puede extenderse hasta la finalización del calendario escolar por períodos continuos, con informe de Junta Médica y del Área de Asistencia Social.");
  assert.equal(third.result.tipo, "respuesta_ia", third.result.error || third.result.respuesta);
  assert.match(third.prompt, /Evidencia normativa principal solicitada[\s\S]*ART[IÍ]CULO 30/);
  assert.match(third.prompt, /quince \(15\) días corridos[\s\S]*cuarenta y cinco \(45\) días corridos más sin goce de haberes/);
  assert.match(third.prompt, /finalización del calendario escolar[\s\S]*Junta Médica[\s\S]*Área de Asistencia Social/);
  assert.match(third.result.respuesta, /15 días/);
  assert.match(third.result.respuesta, /45 días corridos adicionales sin goce/);
  assert.match(third.result.respuesta, /finalización del calendario escolar/);
  assert.match(third.result.respuesta, /Junta Médica.*Área de Asistencia Social/);

  const abbreviatedSources = sources.map((source) => ({ ...source, url: "mock://v37-principal-abbreviated-days" }));
  const abbreviated = await runWithSources(thirdQuestion, abbreviatedSources, { "mock://v37-principal-abbreviated-days": licenseV111Real },
    "El artículo 30 permite hasta 15 días con goce íntegro de haberes por año para la atención del grupo familiar. La licencia puede ampliarse hasta 45 días adicionales sin goce de haberes.");
  assert.equal(abbreviated.result.tipo, "respuesta_ia", abbreviated.result.error || abbreviated.result.respuesta);

  const incorrectPay = await runWithSources(thirdQuestion, sources, { "mock://v37-principal": licenseV111Real },
    "El artículo 30 permite quince días remunerados y cuarenta y cinco días adicionales también con goce íntegro de haberes.");
  assert.notEqual(incorrectPay.result.tipo, "respuesta_ia");
});

test("v3.7: una respuesta interpretativa rechazada no queda en caché y permite una generación corregida", async () => {
  const url = "mock://v37-no-cache-rejected";
  const sourceManifest = { version: "v37-no-cache", fuentes: [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015", url, activo: true }] };
  const question = "Que establece el articulo 22 del Decreto 1092/2015 si ya utilice toda mi licencia y me reincorpore hace dos años?";
  const before = requests.length;
  const previousAnswer = mockAnswer;
  const payloads: Record<string, unknown> = { [url]: licenseV111Real };
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (requested) => requested === "mock://manifest" ? sourceManifest : payloads[requested], groqClient: mockClient });
  try {
    mockAnswer = "No dispongo del contenido del artículo 22 del Decreto 1092/2015.";
    const rejected = await runGroqWorkflow({ pregunta: question });
    assert.notEqual(rejected.tipo, "respuesta_ia");
    assert.equal(rejected.error, "unsupported_main_evidence_rejected");
    assert.equal(requests.length, before + 1);
    now += 1000;
    mockAnswer = "Para la licencia de largo tratamiento, el artículo 22 dispone que deben transcurrir cinco años desde el reintegro para una nueva licencia.";
    const corrected = await runGroqWorkflow({ pregunta: question });
    assert.equal(corrected.tipo, "respuesta_ia", corrected.error || corrected.respuesta);
    assert.equal(requests.length, before + 2);
  } finally { mockAnswer = previousAnswer; }
});

test("v3.7 final: el artículo 22 distingue el plazo de períodos discontinuos del reintegro y valida el cálculo por condición", async () => {
  const url = "mock://v37-final-article22-conditions";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const discontinuousQuestion = "Explica qué condición establece el artículo 22 del Decreto 1092/2015 para períodos discontinuos sin uso de licencias.";
  const validDiscontinuous = await runWithSources(discontinuousQuestion, sources, { [url]: licenseV111Real },
    "El artículo 22 dispone que, entre períodos discontinuos, no debe mediar un término de tres años sin haber hecho uso de licencias por este tipo; si transcurre ese lapso, los períodos no se consideran y el docente conserva derecho al lapso total.");
  assert.equal(validDiscontinuous.result.tipo, "respuesta_ia", validDiscontinuous.result.error || validDiscontinuous.result.respuesta);
  const wrongDiscontinuous = await runWithSources(discontinuousQuestion, sources, { [url]: licenseV111Real },
    "El artículo 22 dispone que, entre períodos discontinuos, deben pasar cinco años sin uso para recuperar el lapso total.");
  assert.notEqual(wrongDiscontinuous.result.tipo, "respuesta_ia");
  assert.equal(wrongDiscontinuous.result.error, "unsupported_normative_citation_rejected");

  const calculationQuestion = "¿Qué establece el artículo 22 del Decreto 1092/2015 si ya utilicé toda mi licencia y me reincorporé hace dos años?";
  const validCalculation = await runWithSources(calculationQuestion, sources, { [url]: licenseV111Real },
    "El artículo 22 establece que, agotado el término máximo, deben transcurrir cinco años para una nueva licencia. Como te reintegraste hace dos años, restan tres años para completar ese plazo.");
  assert.equal(validCalculation.result.tipo, "respuesta_ia", validCalculation.result.error || validCalculation.result.respuesta);
  const wrongCalculation = await runWithSources(calculationQuestion, sources, { [url]: licenseV111Real },
    "El artículo 22 establece que, para períodos discontinuos, deben pasar tres años sin uso. Como te reintegraste hace dos años, resta un año para completar el plazo máximo aplicable.");
  assert.notEqual(wrongCalculation.result.tipo, "respuesta_ia");
  assert.equal(wrongCalculation.result.error, "unsupported_normative_citation_rejected");
});

test("v3.7.1: reproduce las tres respuestas originales de Groq y corrige los falsos positivos sin aceptar contradicciones", async () => {
  assert.equal(groqWindowsNumericDiagnostic.length, 3);
  assert.deepEqual(groqWindowsNumericDiagnostic.map((record: any) => record.case), [1, 2, 3]);
  const sourceUrl = "mock://v371-real-responses";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes", url: sourceUrl, activo: true }];
  const diagnostics: string[] = [];
  let case2Diagnostics: string[] = [];
  let case3Diagnostics: string[] = [];
  const originalWarn = console.warn;
  console.warn = (...values: unknown[]) => diagnostics.push(values.map((value) => String(value)).join(" "));
  try {
    const [case1, case2, case3] = groqWindowsNumericDiagnostic;
    const rawAnswer = (record: any) => record.rawGroqResponsesBeforeValidation[0].response as string;
    assert.ok(rawAnswer(case1).includes("Artículo\u202F22"), "se conserva el espacio Unicode estrecho de la respuesta original");
    assert.ok(rawAnswer(case2).includes("**Acumulación**"), "se conserva el Markdown original");
    assert.ok(rawAnswer(case3).includes("**Ampliación excepcional**"), "se conserva el Markdown original");
    assert.match(case1.contextSentToGroq, /Consulta del docente:[\s\S]*articulo 22/i);

    const first = await runWithSources(case1.query, sources, { [sourceUrl]: licenseV111Real }, rawAnswer(case1));
    assert.equal(first.generated, true);
    assert.equal(first.result.tipo, "respuesta_ia", `${first.result.error || first.result.respuesta} ${diagnostics.join("\n")}`);
    assert.equal(first.result.origen, "groq_rag");
    assert.match(first.result.respuesta, /cinco \(5\) años/);
    assert.match(first.result.respuesta, /reincorporado hace dos años/);
    const contextBlocks = (prompt: string) => prompt.split(/(?=### Fragmento \d+)/).filter((block) => block.includes("### Fragmento"));
    const firstBlocks = contextBlocks(first.prompt);
    assert.equal(firstBlocks.length, 2);
    assert.ok(firstBlocks.some((block) => /Artículo\/s: 22/.test(block)));
    assert.ok(firstBlocks.some((block) => /Artículo\/s: 20/.test(block)));
    assert.doesNotMatch(first.prompt, /Tipo: resumen/);

    const case2DiagnosticStart = diagnostics.length;
    const second = await runWithSources(case2.query, sources, { [sourceUrl]: licenseV111Real }, rawAnswer(case2));
    case2Diagnostics = diagnostics.slice(case2DiagnosticStart);
    assert.equal(second.generated, true);
    assert.equal(second.result.origen, "local_rag_fallback");
    assert.equal(second.result.error, "unsupported_normative_citation_rejected");
    assert.doesNotMatch(second.result.respuesta, /más de 3 años/);
    assert.match(second.result.respuesta, /ART[IÍ]CULO 22/);
    const secondBlocks = contextBlocks(second.prompt);
    assert.equal(secondBlocks.length, 2);
    assert.ok(secondBlocks.some((block) => /Artículo\/s: 22/.test(block)));
    assert.ok(secondBlocks.some((block) => /Artículo\/s: 20/.test(block)));
    assert.doesNotMatch(second.prompt, /Artículo\/s: 21|Artículo\/s: 16|Tipo: resumen/);

    const correctThreshold = await runWithSources(case2.query, sources, { [sourceUrl]: licenseV111Real },
      "El artículo 22 establece que los períodos discontinuos se acumulan siempre que entre ellos no medie un término de tres años sin haber hecho uso de licencias; si transcurre ese lapso, los períodos anteriores no serán considerados y el docente tendrá derecho al lapso total.");
    assert.equal(correctThreshold.result.tipo, "respuesta_ia", correctThreshold.result.error || correctThreshold.result.respuesta);
    const invertedThreshold = await runWithSources(case2.query, sources, { [sourceUrl]: licenseV111Real },
      "El artículo 22 establece que, si no transcurre el término de tres años sin uso entre períodos discontinuos, los anteriores no serán considerados y el docente recupera el lapso total.");
    assert.notEqual(invertedThreshold.result.tipo, "respuesta_ia");

    const article20Question = "Explica los plazos del artículo 20 del Decreto 1092/2015.";
    const validArticle20 = await runWithSources(article20Question, sources, { [sourceUrl]: licenseV111Real },
      "El artículo 20 establece un (1) año con goce íntegro de haberes, seis (6) meses más con el cincuenta por ciento (50%) de haberes y seis (6) meses sin goce de haberes.");
    assert.equal(validArticle20.result.tipo, "respuesta_ia", validArticle20.result.error || validArticle20.result.respuesta);
    const swappedArticle20 = await runWithSources(article20Question, sources, { [sourceUrl]: licenseV111Real },
      "El artículo 20 establece un (1) año sin goce de haberes, seis (6) meses más con goce íntegro y seis (6) meses con el cincuenta por ciento (50%) de haberes.");
    assert.notEqual(swappedArticle20.result.tipo, "respuesta_ia");

    const continuityQuestion = "¿Qué excepción contempla el artículo 30 del Decreto 1092/2015 para extender la licencia hasta el calendario escolar?";
    for (const wrongCondition of [
      "El artículo 30 permite excepcionalmente extenderla hasta la finalización del calendario escolar por períodos discontinuos, con informe de Junta Médica y Asistencia Social.",
      "El artículo 30 permite excepcionalmente extenderla hasta la finalización del calendario escolar; no es necesario que los períodos sean continuos.",
    ]) {
      const contradictedContinuity = await runWithSources(continuityQuestion, sources, { [sourceUrl]: licenseV111Real }, wrongCondition);
      assert.notEqual(contradictedContinuity.result.tipo, "respuesta_ia");
      assert.equal(contradictedContinuity.result.error, "unsupported_normative_citation_rejected");
    }

    const userQuantityQuestion = "Si ya agoté 45 días de licencia del artículo 30 del Decreto 1092/2015, ¿qué plazo remunerado establece?";
    const wronglyAttributedUserQuantity = await runWithSources(userQuantityQuestion, sources, { [sourceUrl]: licenseV111Real },
      "En tu caso, agotaste 45 días, pero el artículo 30 permite hasta 45 días remunerados por año.");
    assert.notEqual(wronglyAttributedUserQuantity.result.tipo, "respuesta_ia");
    assert.equal(wronglyAttributedUserQuantity.result.error, "unsupported_normative_citation_rejected");

    const case3DiagnosticStart = diagnostics.length;
    const third = await runWithSources(case3.query, sources, { [sourceUrl]: licenseV111Real }, rawAnswer(case3));
    case3Diagnostics = diagnostics.slice(case3DiagnosticStart);
    assert.equal(third.generated, true);
    assert.equal(third.result.origen, "local_rag_fallback");
    assert.equal(third.result.error, "unsupported_normative_citation_rejected");
    assert.doesNotMatch(third.result.respuesta, /hasta el final del calendario escolar/);
    const thirdBlocks = contextBlocks(third.prompt);
    assert.equal(thirdBlocks.length, 1);
    assert.match(thirdBlocks[0], /Artículo\/s: 30/);
    assert.doesNotMatch(third.prompt, /Tipo: resumen/);
  } finally {
    console.warn = originalWarn;
  }
  const warning2 = case2Diagnostics.find((entry) => entry.includes("unsupported_normative_citation_rejected") && entry.includes('"article":"20"'));
  assert.equal(warning2, undefined, "las cantidades del artículo 20 correctamente vinculadas a su condición no deben producir falsos positivos");
  const diagnostic2 = case2Diagnostics.find((entry) => entry.includes("documented_temporal_boundary_misstated"));
  assert.ok(diagnostic2, "la respuesta del caso 2 debe rechazarse por cambiar el umbral exacto a 'más de tres años'");
  const warning3 = case3Diagnostics.find((entry) => entry.includes("documented_continuity_condition_omitted"));
  assert.ok(warning3);
  const warning3Details = JSON.parse(warning3.slice(warning3.indexOf("{")));
  assert.deepEqual(warning3Details.unsupported_numeric_claims, [{ reason: "documented_continuity_condition_omitted" }],
    "la repetición de los quince días aportados por el usuario no debe aparecer como cifra normativa inválida");
  assert.ok(warning3.includes("documented_continuity_condition_omitted"), "el caso 3 conserva la condición de períodos continuos para la ampliación excepcional");
  assert.match(groqWindowsNumericDiagnostic[2].contextSentToGroq, /ART[IÍ]CULO 30/);
});

test("v3.7 final: asocia cantidades y condiciones por segmento aun dentro de una misma oración", async () => {
  const url = "mock://v37-final-article30-conditions";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const question = "Explica qué alternativas de licencia por atención familiar contempla el artículo 30 del Decreto 1092/2015.";
  const valid = await runWithSources(question, sources, { [url]: licenseV111Real },
    "El artículo 30 contempla hasta 15 días corridos con goce de haberes y hasta 45 días corridos adicionales sin goce de haberes.");
  assert.equal(valid.result.tipo, "respuesta_ia", valid.result.error || valid.result.respuesta);
  const wordsAndEnumeration = await runWithSources(question, sources, { [url]: licenseV111Real },
    "El artículo 30 prevé quince (15) días corridos con goce de haberes, y cuarenta y cinco (45) días corridos adicionales sin goce de haberes.");
  assert.equal(wordsAndEnumeration.result.tipo, "respuesta_ia", wordsAndEnumeration.result.error || wordsAndEnumeration.result.respuesta);
  const swapped = await runWithSources(question, sources, { [url]: licenseV111Real },
    "El artículo 30 contempla hasta 15 días corridos sin goce de haberes y hasta 45 días corridos adicionales con goce de haberes.");
  assert.notEqual(swapped.result.tipo, "respuesta_ia");
  assert.equal(swapped.result.error, "unsupported_normative_citation_rejected");
  const paid45 = await runWithSources(question, sources, { [url]: licenseV111Real },
    "El artículo 30 concede hasta 45 días corridos remunerados para atender al grupo familiar.");
  assert.notEqual(paid45.result.tipo, "respuesta_ia");
});

test("v3.7 final: validación y referencias usan únicamente los fragmentos enviados después del presupuesto", async () => {
  const url = "mock://v37-final-budget-evidence";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const expanded = structuredClone(licenseV111Real);
  const article20 = expanded.find((record: any) => String(record.articulo) === "20");
  article20.contenido = `${article20.contenido}\n${article20.contenido.repeat(55)}`;
  const question = "Explica qué regula el artículo 22 del Decreto 1092/2015 sobre el reintegro.";
  const events: string[] = [];
  const originalLog = console.log;
  console.log = (...values: unknown[]) => events.push(values.map((value) => typeof value === "string" ? value : JSON.stringify(value)).join(" "));
  let outcome: Awaited<ReturnType<typeof runWithSources>>;
  try {
    outcome = await runWithSources(question, sources, { [url]: expanded },
      "El artículo 20 del Decreto 1092/2015 reconoce hasta un año de licencia con goce íntegro de haberes.");
  } finally { console.log = originalLog; }
  assert.equal(outcome.generated, true);
  const budgetEvent = events.find((event) => event.includes("provider_request")) || "";
  assert.match(budgetEvent, /fragmentosEnviados[^\n]*1/);
  assert.match(budgetEvent, /descartadosPorPresupuesto[^\n]*[1-9]/);
  const blocks = outcome.prompt.split(/(?=### Fragmento \d+)/).filter((block) => block.includes("### Fragmento"));
  const primaryBlocks = blocks.filter((block) => /Rol: Evidencia normativa principal solicitada/.test(block));
  assert.ok(primaryBlocks.some((block) => /Artículo\/s: 22/.test(block) && /ART[IÍ]CULO 22/.test(block)));
  assert.equal(blocks.some((block) => /Artículo\/s: 20/.test(block) && /Contenido:\s*\[?ART[IÍ]CULO 20/.test(block)), false,
    "el bloque de artículo 20 no debe estar en el prompt si se descartó para cumplir el presupuesto");
  assert.equal(outcome.result.origen, "local_rag_fallback");
  assert.equal(outcome.result.error, "unsupported_normative_citation_rejected");
  assert.doesNotMatch(outcome.result.respuesta, /reconoce hasta un año de licencia/);
  assert.equal(outcome.result.articulos.length, 1);
  assert.match(outcome.result.articulos[0].articulo, /22/);
});

test("v3.7 final: todos los artículos principales solicitados quedan protegidos y una falta impide la comparación", async () => {
  const url = "mock://v37-final-multiple-primary";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const question = "Compara las condiciones de los artículos 22 y 30 del Decreto 1092/2015.";
  const answer = "El artículo 22 regula el cómputo de períodos discontinuos y el derecho al lapso total cuando se cumple la condición de falta de uso. El artículo 30 contempla la atención de un miembro del grupo familiar, con un período inicial con goce de haberes y una ampliación sin goce.";
  const outcome = await runWithSources(question, sources, { [url]: licenseV111Real }, answer);
  assert.equal(outcome.result.tipo, "respuesta_ia", outcome.result.error || outcome.result.respuesta);
  const blocks = outcome.prompt.split(/(?=### Fragmento \d+)/).filter((block) => block.includes("### Fragmento"));
  const primaryBlocks = blocks.filter((block) => /Rol: Evidencia normativa principal solicitada/.test(block));
  assert.ok(primaryBlocks.some((block) => /Artículo\/s: 22/.test(block) && /ART[IÍ]CULO 22/.test(block)));
  assert.ok(primaryBlocks.some((block) => /Artículo\/s: 30/.test(block) && /ART[IÍ]CULO 30/.test(block)));
  assert.equal((requests.at(-1).messages[1].content.match(/Rol: Evidencia normativa principal solicitada/g) || []).length, 2);

  const missingUrl = "mock://v37-final-multiple-primary-missing";
  const missingSources = [{ ...sources[0], url: missingUrl }];
  const before = requests.length;
  const missing = await runWithSources("Compara los artículos 22 y 999 del Decreto 1092/2015.", missingSources,
    { [missingUrl]: licenseV111Real }, "No debe consultarse el modelo ni completar artículos ausentes.");
  assert.equal(missing.generated, false);
  assert.equal(requests.length, before);
  assert.match(missing.result.respuesta, /no contiene el\/los artículo\/s solicitado\/s: 999/i);
});

test("v3.7 final: el fallback de una disposición agrupada conserva solo el artículo principal", async () => {
  const url = "mock://v37-final-grouped-fallback";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const original20 = licenseV111Real.find((record: any) => String(record.articulo) === "20").contenido;
  const original21 = licenseV111Real.find((record: any) => String(record.articulo) === "21").contenido;
  const original22 = licenseV111Real.find((record: any) => String(record.articulo) === "22").contenido;
  const grouped = [{ articulo: "20, 21, 22", contenido: `${original20}\n\n${original21}\n\n${original22}` }];
  const outcome = await runWithSources("Explica la condición del artículo 21 del Decreto 1092/2015.", sources,
    { [url]: grouped }, "El artículo 21 del Decreto 1092/2015 concede 99 meses de licencia con goce de haberes.");
  assert.equal(outcome.generated, true);
  assert.match(outcome.prompt, /Evidencia normativa principal solicitada[\s\S]*ART[IÍ]CULO 21/);
  assert.equal(outcome.result.origen, "local_rag_fallback");
  assert.match(outcome.result.respuesta, /ART[IÍ]CULO 21/);
  assert.doesNotMatch(outcome.result.respuesta, /ART[IÍ]CULO 20|ART[IÍ]CULO 22/);
  assert.equal(outcome.result.articulos.length, 1);
  assert.match(outcome.result.articulos[0].articulo, /21/);
});

test("v3.7 final: mantiene el alcance documental en Ley 3122, Decreto 533 y Ley 26058", async () => {
  const lawSource = [{ id: "estatuto_docente_ley_3122", dominio: "estatuto", referencia: "Ley Provincial 3122", url: "mock://v37-final-law3122", activo: true }];
  const lawAnswer = "El artículo 6 de la Ley Provincial 3122 reconoce estabilidad en el cargo y una remuneración justa, dentro de los términos del Estatuto.";
  const law = await runWithSources("Explica qué derechos reconoce el artículo 6 de la Ley Provincial 3122.", lawSource,
    { "mock://v37-final-law3122": estatutoRegression }, lawAnswer);
  assert.equal(law.result.tipo, "respuesta_ia", law.result.error || law.result.respuesta);
  assert.match(law.prompt, /ART[IÍ]CULO 6/);
  assert.ok(requests.at(-1).max_tokens <= 600, "una interpretación simple no debe reservar salida de consulta compleja");

  const mobilitySource = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://v37-final-decreto533", activo: true }];
  const beforeMobility = requests.length;
  const mobility = await runWithSources("¿Qué establece el artículo 6 del Decreto 533/2021?", mobilitySource,
    { "mock://v37-final-decreto533": decreto533 }, "No debe consultarse Groq.");
  assert.equal(mobility.generated, false);
  assert.equal(requests.length, beforeMobility);
  assert.match(mobility.result.respuesta, /primer docente suplente/);

  const nationalSource = [{ id: "ley_26058_educacion_tecnico_profesional", dominio: "educacion_tecnico_profesional", referencia: "Ley Nacional 26.058", url: "mock://v37-final-law26058", activo: true }];
  const national = await runWithSources("Explica los fines y objetivos del artículo 6 de la Ley Nacional 26058.", nationalSource,
    { "mock://v37-final-law26058": ley26058 }, "El artículo 6 de la Ley Nacional 26058 establece fines para estructurar una política nacional y federal de Educación Técnico Profesional y fortalecer su organización.");
  assert.equal(national.result.tipo, "respuesta_ia", national.result.error || national.result.respuesta);
  assert.match(national.prompt, /Ley Nacional 26\.058/);
  assert.match(national.prompt, /ART[IÍ]CULO 6/);
});

test("v3.7 final: falta de datos del caso permite una abstención delimitada sin filtrar cantidades a logs", async () => {
  const url = "mock://v37-final-abstention";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const question = "¿Qué establece el artículo 22 del Decreto 1092/2015 sobre el reintegro y cuántos años me restan?";
  const before = requests.length;
  const warnings: string[] = [];
  const originalWarn = console.warn;
  console.warn = (...values: unknown[]) => warnings.push(values.map(String).join(" "));
  try {
    const outcome = await runWithSources(question, sources, { [url]: licenseV111Real },
      "El artículo 22 establece cinco años desde el reintegro para una nueva licencia. No puedo determinar cuántos años te restan sin saber cuándo te reincorporaste.");
    assert.equal(outcome.result.tipo, "respuesta_ia", outcome.result.error || outcome.result.respuesta);
    assert.match(outcome.result.respuesta, /no puedo determinar/i);
    assert.equal(requests.length, before + 1);
    assert.equal(warnings.some((warning) => /"amount"\s*:\s*\d+|pasaron dos años|reincorporaste hace dos años/i.test(warning)), false);
  } finally { console.warn = originalWarn; }
});

test("v3.7 final: la cita del artículo no basta si la respuesta es evasiva o desarrolla solo un complemento", async () => {
  const url = "mock://v37-final-sufficiency";
  const sources = [{ id: "licencias_docentes_provincial", dominio: "licencias", referencia: "Decreto Acuerdo 1092/2015", url, activo: true }];
  const question = "Explica la regla de reintegro del artículo 22 del Decreto 1092/2015 después de agotar el plazo máximo.";
  for (const answer of [
    "El artículo 22 del Decreto 1092/2015 establece el artículo que preguntaste sobre reintegro y plazo máximo.",
    "La licencia de largo tratamiento y el reintegro que mencionás se relacionan con el artículo 22 del Decreto 1092/2015.",
    "El artículo 22 del Decreto 1092/2015 se cita aquí; la regla explicada es únicamente la del artículo 21, sobre alta médica y reintegro.",
  ]) {
    const outcome = await runWithSources(question, sources, { [url]: licenseV111Real }, answer);
    assert.notEqual(outcome.result.tipo, "respuesta_ia", answer);
    assert.match(outcome.result.respuesta, /No pude validar la interpretación generada/i);
    assert.doesNotMatch(outcome.result.respuesta, /establece el artículo que preguntaste|la regla explicada es únicamente/i);
  }
});

test("v3: nomenclador solicita precisión si hay más de una jornada compatible", async () => {
  const before = requests.length;
  const result = await queryNomencladores("¿Cuántas horas reloj semanales tiene un maestro de grado de escuela común?");
  assert.equal(result.tipo, "aclaracion"); assert.match(result.respuesta, /Jornada Extendida/); assert.match(result.respuesta, /Jornada Completa/); assert.equal(requests.length, before);
});

test("v3 auditoría: comparación de jornadas resuelve los registros por separado", async () => {
  const result = await queryNomencladores("Compará Maestro de Grado Jornada Completa vs. Maestro de Grado Jornada Extendida de escuela común");
  assert.equal(result.dominio, "nomenclador"); assert.ok(result.referencias.some((reference: string) => /CAT2431-052/.test(reference))); assert.ok(result.referencias.some((reference: string) => /CAT2431-046/.test(reference)));
  assert.match(result.respuesta, /Jornada Completa/); assert.match(result.respuesta, /Jornada Extendida/); assert.match(result.respuesta, /2431\/2016/);
});

test("v3 auditoría: consultas acentuadas y sin acentos mantienen la resolución documental", async () => {
  const accented = await queryNomencladores("¿Cuántas horas reloj tiene un maestro de grado de jornada completa de escuela común?");
  const unaccented = await queryNomencladores("Cuantas horas reloj tiene un maestro de grado de jornada completa de escuela comun?");
  assert.ok(accented.referencias.some((reference: string) => /CAT2431-052/.test(reference))); assert.ok(unaccented.referencias.some((reference: string) => /CAT2431-052/.test(reference)));
  assert.match(accented.respuesta, /Horas reloj semanales: 40/); assert.match(unaccented.respuesta, /Horas reloj semanales: 40/);
});

test("v3 auditoría: más de cinco registros reales se examinan y diferencia Maestro Especial de Maestro de Grado", async () => {
  assert.ok(diverseGeneralList.registros.length > 5);
  const result = await queryNomencladores("¿Cuántas horas reloj tiene un Maestro Especial de Jornada Simple de Nivel Primario Común?", diverseGeneralList);
  assert.ok(result.referencias.some((reference: string) => /CAT2431-065/.test(reference))); assert.match(result.respuesta, /Maestro Especial Escuela JS - Primario Común/);
  assert.match(result.respuesta, /Horas reloj semanales: 12/); assert.doesNotMatch(result.respuesta, /CAT2431-052|Maestro de Grado Jornada Completa/);
});

test("v3 auditoría: cargos compuestos Secretario y Prosecretario no se confunden", async () => {
  const result = await queryNomencladores("Compará Secretario de 2da. de Nivel Secundario y Educación Artística con Prosecretario de 2da. de Nivel Secundario y Educación Artística", diverseGeneralList);
  assert.ok(result.referencias.some((reference: string) => /CAT2431-115/.test(reference))); assert.ok(result.referencias.some((reference: string) => /CAT2431-116/.test(reference)));
  assert.match(result.respuesta, /Secretario de 2da\./); assert.match(result.respuesta, /Prosecretario de 2da\./);
});

test("v3 auditoría: Director y Vicedirector se comparan como roles independientes", async () => {
  const result = await queryNomencladores("Compará Director común 1ra. cat. Anexo Albergue JC vs. Vicedirector Común 1ra. cat. JC", diverseGeneralList);
  assert.ok(result.referencias.some((reference: string) => /CAT2431-028/.test(reference))); assert.ok(result.referencias.some((reference: string) => /CAT2431-059/.test(reference)));
  assert.match(result.respuesta, /Director común/); assert.match(result.respuesta, /Vicedirector Común/);
});

test("v3 auditoría: comparación entre niveles identifica cada registro y su norma", async () => {
  const result = await queryNomencladores("Compará Director JIN 1ra. cat. vs Director común 1ra. cat. Anexo Albergue JC", diverseGeneralList);
  assert.ok(result.referencias.some((reference: string) => /CAT2431-018/.test(reference))); assert.ok(result.referencias.some((reference: string) => /CAT2431-028/.test(reference)));
  assert.match(result.respuesta, /Educación Inicial/); assert.match(result.respuesta, /Nivel Primario Común/); assert.match(result.respuesta, /Decreto Acuerdo 2431\/2016/);
});

test("operativo v3.1: abreviatura Director de Centro Educativo resuelve el cargo institucional", async () => {
  assert.equal(generalRealList.registros.length, 186); assert.equal(centersRealList.registros.length, 20);
  const before = requests.length;
  const result = await queryNomencladores("Compara un Director de Centro Educativo con un Director de Jardín Maternal Pasitos Cuidados", generalRealList, centersRealList);
  assert.equal(requests.length, before); assert.equal(result.tipo, "respuesta_local", result.respuesta);
  assert.match(result.respuesta, /Director General/); assert.match(result.respuesta, /Director\/a de Jardín Maternal/);
  assert.doesNotMatch(result.respuesta, /CAT2453-CE|CAT-1480/);
  assert.ok(result.referencias.some((reference: string) => /2453\/2019/.test(reference)));
  assert.ok(result.referencias.some((reference: string) => /1480\/2019/.test(reference)));
  assert.ok(result.referencias.some((reference: string) => /CAT2453-CE-001/.test(reference)));
  assert.ok(result.referencias.some((reference: string) => /CAT-1480-2019-09/.test(reference)));
});

test("auditoría final RAG v3.1: alias Director de Centro Educativo aclara si el catálogo ofrece dos categorías", async () => {
  const centersWithAlternative = structuredClone(centersRealList);
  const director = centersWithAlternative.registros.find((record: any) => record.id === "CAT2453-CE-001");
  assert.ok(director);
  centersWithAlternative.registros.push({ ...director, id: "TEST-CAT2453-CE-001-ALT", nivel_educativo: "Inicial" });
  const result = await queryNomencladores("Compara un Director de Centro Educativo con un Director de Jardín Maternal Pasitos Cuidados", generalRealList, centersWithAlternative);
  assert.equal(result.tipo, "aclaracion"); assert.match(result.respuesta, /Alternativas documentadas/);
  assert.match(result.respuesta, /Director General/); assert.match(result.respuesta, /nivel educativo/);
});

test("auditoría final RAG v3.1: institución al final no resuelve un Director General ambiguo", async () => {
  const centersWithAlternative = structuredClone(centersRealList);
  const director = centersWithAlternative.registros.find((record: any) => record.id === "CAT2453-CE-001");
  assert.ok(director);
  centersWithAlternative.registros.push({ ...director, id: "TEST-CAT2453-CE-001-SCOPE", nivel_educativo: "Inicial" });
  const result = await queryNomencladores("Compara Director General con Vicedirector de Centros Educativos", generalRealList, centersWithAlternative);
  assert.equal(result.tipo, "aclaracion"); assert.match(result.respuesta, /Alternativas documentadas|Alternativas:/);
  assert.match(result.respuesta, /Director General/); assert.match(result.respuesta, /Vicedirector/);
});

test("operativo v3.1: calificadores compartidos resuelven comparación de jornadas con corpus completo", async () => {
  assert.equal(generalRealList.registros.length, 186);
  const before = requests.length;
  const result = await queryNomencladores("Compara un maestro de grado de jornada completa con un maestro de grado de jornada extendida de nivel primario común", generalRealList);
  assert.equal(requests.length, before); assert.equal(result.tipo, "respuesta_local", result.respuesta);
  assert.match(result.respuesta, /Horas reloj semanales: 40/); assert.match(result.respuesta, /Horas reloj semanales: 35/);
  assert.match(result.respuesta, /Jornada: Completa/); assert.match(result.respuesta, /Jornada: Extendida/);
  assert.match(result.respuesta, /Cargo: Maestro de Grado Jornada Completa\nNivel\/modalidad:/);
  assert.doesNotMatch(result.respuesta, /CAT2431-/); assert.doesNotMatch(result.respuesta, /;.*Horas reloj/);
  assert.ok(result.referencias.some((reference: string) => /2431\/2016/.test(reference)));
  assert.ok(result.referencias.some((reference: string) => /CAT2431-052/.test(reference)));
  assert.ok(result.referencias.some((reference: string) => /CAT2431-046/.test(reference)));
});

test("auditoría final RAG v3.1: el corpus real completo identifica la consulta operativa de Maestro de Grado JC", async () => {
  assert.equal(generalRealList.registros.length, 186); assert.equal(centersRealList.registros.length, 20);
  const before = requests.length;
  const result = await queryNomencladores("¿Cuántas horas reloj semanales y puntos de incompatibilidad tiene un maestro de grado de jornada completa de una escuela común?", generalRealList, centersRealList);
  assert.equal(requests.length, before); assert.equal(result.tipo, "respuesta_local");
  assert.match(result.respuesta, /Horas reloj semanales: 40/); assert.match(result.respuesta, /Puntos de incompatibilidad: 36/);
  assert.match(result.respuesta, /Decreto Acuerdo 2431\/2016/); assert.ok(result.referencias.some((reference: string) => /CAT2431-052/.test(reference)));
  assert.doesNotMatch(result.respuesta, /CAT2453-CE|CAT-1480/);
});

test("auditoría final RAG v3.1: métricas iguales permiten respuesta; otras métricas divergentes piden desambiguar", async () => {
  const variedCenters = structuredClone(centersRealList);
  const firstVice = variedCenters.registros.find((record: any) => /vicedirector/i.test(record.categoria));
  assert.ok(firstVice);
  firstVice.puntos_salariales += 1;
  firstVice.puntaje_incompatibilidad += 1;
  const hoursOnly = await queryNomencladores("¿Cuántas horas reloj tiene un vicedirector de Centros Educativos?", generalRealList, variedCenters);
  assert.equal(hoursOnly.tipo, "respuesta_local"); assert.match(hoursOnly.respuesta, /Horas reloj semanales: 35/);
  assert.doesNotMatch(hoursOnly.respuesta, /Puntos salariales:|Puntos de incompatibilidad:/);
  const salary = await queryNomencladores("¿Cuántos puntos salariales tiene un vicedirector de Centros Educativos?", generalRealList, variedCenters);
  assert.equal(salary.tipo, "aclaracion"); assert.match(salary.respuesta, /Alternativas:/);
  const incompatibility = await queryNomencladores("¿Cuántos puntos de incompatibilidad tiene un vicedirector de Centros Educativos?", generalRealList, variedCenters);
  assert.equal(incompatibility.tipo, "aclaracion"); assert.match(incompatibility.respuesta, /Alternativas:/);
});

test("auditoría final RAG v3.1: comparación conserva instituciones y niveles distintos", async () => {
  const institutions = await queryNomencladores("Compara Director de Centro Comunitario con Director de Centro Educativo", generalRealList, centersRealList);
  assert.equal(institutions.tipo, "respuesta_local", institutions.respuesta);
  assert.ok(institutions.referencias.some((reference: string) => /CAT2431-086/.test(reference)));
  assert.ok(institutions.referencias.some((reference: string) => /CAT2453-CE-001/.test(reference)));
  const levels = await queryNomencladores("Compara Director JIN 1ra. cat. con Director común 1ra. cat. Anexo Albergue JC", generalRealList, centersRealList);
  assert.equal(levels.tipo, "respuesta_local", levels.respuesta);
  assert.ok(levels.referencias.some((reference: string) => /CAT2431-018/.test(reference)));
  assert.ok(levels.referencias.some((reference: string) => /CAT2431-028/.test(reference)));
});

test("operativo v3.1: el nomenclador solicita precisión y ofrece alternativas cuando la comparación sigue ambigua", async () => {
  const result = await queryNomencladores("Compara un Director con un Vicedirector", generalRealList, centersRealList);
  assert.equal(result.tipo, "aclaracion"); assert.match(result.respuesta, /Alternativas documentadas/);
  assert.match(result.respuesta, /nivel educativo|institución|denominación exacta del cargo/);
  assert.match(result.respuesta, /director|vicedirector/i);
});

test("operativo v3.1: una institución compartida se propaga sin colapsar cargos distintos", async () => {
  const result = await queryNomencladores("Compara Director General con Vicedirector de nivel inicial de Centros Educativos", generalRealList, centersRealList);
  assert.equal(result.tipo, "respuesta_local", result.respuesta); assert.match(result.respuesta, /Director General/);
  assert.match(result.respuesta, /Vicedirector Educación Inicial/); assert.match(result.respuesta, /Centros Educativos/);
});

test("auditoría final RAG v3.1: un nivel al final no se impone a cargos con descriptores distintos", async () => {
  const result = await queryNomencladores("Compara Director JIN 1ra. cat. con Director común 1ra. cat. de Nivel Primario Común", generalRealList, centersRealList);
  assert.equal(result.tipo, "aclaracion"); assert.match(result.respuesta, /Alternativas documentadas/);
  assert.match(result.respuesta, /Director JIN|Director común/);
});

test("operativo v3.1: vicedirectores de Centros con métricas coincidentes se responden sin aclaración", async () => {
  const before = requests.length;
  const result = await queryNomencladores("¿Cuántas horas reloj y puntos de incompatibilidad tiene un vicedirector de Centros Educativos?", generalRealList, centersRealList);
  assert.equal(requests.length, before); assert.equal(result.tipo, "respuesta_local");
  assert.match(result.respuesta, /Inicial/); assert.match(result.respuesta, /Primaria/); assert.match(result.respuesta, /Secundaria/);
  assert.match(result.respuesta, /Horas reloj semanales: 35/); assert.match(result.respuesta, /Puntos de incompatibilidad: 30/);
});

test("v3 auditoría: comparación informa ausencia de horas reloj y compara solo magnitudes presentes", async () => {
  const result = await queryNomencladores("Compará Maestro de Grado Jornada Completa con Hora Cátedra Nivel Secundario", diverseGeneralList);
  assert.ok(result.referencias.some((reference: string) => /CAT2431-052/.test(reference)), `${JSON.stringify(result.referencias)} ${result.respuesta}`); assert.ok(result.referencias.some((reference: string) => /CAT2431-106/.test(reference)), JSON.stringify(result.referencias));
  assert.match(result.respuesta, /Horas reloj semanales: no hay datos compatibles en todos los registros/);
  assert.match(result.respuesta, /Puntos de incompatibilidad:.*registra 35 más que/s);
});

test("v3 auditoría: una POF se incluye solo si se solicita y aporta el registro institucional", async () => {
  assert.equal(completeCentersList.registros.length, 20);
  const result = await queryNomencladores("¿Cuántas horas reloj tiene un Maestro de Grado Jornada Extendida de la POF de Centros Educativos?", generalList, completeCentersList);
  assert.ok(result.referencias.some((reference: string) => /CAT2453-CE-017/.test(reference))); assert.match(result.respuesta, /POF Centro Educativo Nº 1 Riberas del Valle/);
  assert.match(result.respuesta, /Horas reloj semanales: 35/); assert.match(result.respuesta, /Jornada: Extendida/);
});

test("v3.6: petición directa 'qué establece' reproduce el artículo de una norma activa sin Groq", async () => {
  const before = requests.length;
  const sources = [{ id: "estatuto_docente_provincial", dominio: "estatuto", referencia: "Ley Provincial 3122 Catamarca", url: "mock://statute-local", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "direct-article", fuentes: sources } : estatutoRegression, groqClient: mockClient });
  const result = await runGroqWorkflow({ pregunta: "¿Qué establece el artículo 6 de la Ley Provincial 3122?", dominio: "estatuto" });
  assert.equal(requests.length, before); assert.equal(result.origen, "local_rag"); assert.match(result.respuesta, /ART[IÍ]CULO 6/); assert.match(result.respuesta, /estabilidad en el cargo/i); assert.doesNotMatch(result.respuesta, /ART[IÍ]CULO 7/); assert.ok(result.referencias.some((reference) => reference.includes("3122")));
});

test("auditoría final: literal aísla el artículo intermedio y conserva encabezados duplicados del mismo artículo", async () => {
  const literalDocument = [{
    articulo: 7, tipo: "articulo", dominio: "estatuto", documento: "Ley Provincial 3122", titulo_articulo: "Artículo 7",
    contenido: "ARTÍCULO 6°.- TEXTO ANTERIOR QUE NO DEBE APARECER.\n[ARTÍCULO 7°]\nCONTENIDO PERTINENTE A7 UNO.\nARTÍCULO 7°.- CONTENIDO PERTINENTE A7 DOS.\nARTÍCULO 8°.- TEXTO POSTERIOR QUE NO DEBE APARECER.",
  }];
  const sources = [{ id: "estatuto_docente_provincial", dominio: "estatuto", referencia: "Ley Provincial 3122 Catamarca", url: "mock://literal-articulo-intermedio", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "literal-middle-article", fuentes: sources } : literalDocument, groqClient: mockClient });
  const before = requests.length;
  const result = await runGroqWorkflow({ pregunta: "Solicito el texto literal del artículo 7 de la Ley Provincial 3122" });
  assert.equal(requests.length, before); assert.equal(result.tipo, "respuesta_local");
  assert.match(result.respuesta, /CONTENIDO PERTINENTE A7 UNO/); assert.match(result.respuesta, /CONTENIDO PERTINENTE A7 DOS/);
  assert.doesNotMatch(result.respuesta, /TEXTO ANTERIOR|TEXTO POSTERIOR|ART[IÍ]CULO 6|ART[IÍ]CULO 8/);
});

test("v3: cuotas por minuto abren enfriamiento y el fallback conserva el texto normativo", async () => {
  now += 10_000;
  let providerCalls = 0;
  const rateLimited: any = { chat: { completions: { create: async () => { providerCalls++; const error: any = new Error("rate limit exceeded per minute"); error.status = 429; error.headers = new Headers({ "retry-after": "30", "x-ratelimit-limit-requests-minute": "30" }); throw error; } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-429", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "429-minute", fuentes: sources } : source, groqClient: rateLimited });
  const [first, second] = await Promise.all([
    runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" }),
    runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" }),
  ]);
  assert.equal(first.origen, "local_rag_fallback_429"); assert.equal(second.origen, "local_rag_fallback_429"); assert.match(first.respuesta, /Facúltase.*cambios de Situación de Revista/s); assert.equal(providerCalls, 1);
});

test("v3: cuota diaria evita reintentos hasta que vence el enfriamiento", async () => {
  now += 10_000;
  let providerCalls = 0;
  const dailyLimited: any = { chat: { completions: { create: async () => { providerCalls++; if (providerCalls === 1) { const error: any = new Error("daily requests per day quota exceeded"); error.status = 429; throw error; } return { choices: [{ message: { content: "La documentación está disponible.", }, finish_reason: "stop" }], usage: {} }; } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-daily", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "429-daily", fuentes: sources } : source, groqClient: dailyLimited });
  await runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" });
  await runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" });
  assert.equal(providerCalls, 1); now += 25 * 60 * 60 * 1000;
  await runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" });
  assert.equal(providerCalls, 2);
});

test("auditoría final: agotamiento diario respeta un reset RPD informado de dos horas", async () => {
  now += 10_000; let providerCalls = 0;
  const limited: any = { chat: { completions: { create: async () => {
    providerCalls++;
    if (providerCalls === 1) { const error: any = new Error("daily requests per day quota exceeded"); error.status = 429; error.headers = new Headers({ "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2h" }); throw error; }
    return { choices: [{ message: { content: "La documentación está disponible." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://rpd-reset-2h", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "rpd-reset-2h", fuentes: sources } : source, groqClient: limited });
  const query = "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021";
  await runGroqWorkflow({ pregunta: query }); now += 2 * 60 * 60 * 1000 - 1; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 1);
  now += 2; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 2);
});

test("auditoría final: TPD y RPD eligen su reset sin intercambiar cabeceras", async () => {
  now += 10_000; let tokenCalls = 0;
  const tokenLimited: any = { chat: { completions: { create: async () => {
    tokenCalls++;
    if (tokenCalls === 1) { const error: any = new Error("daily tokens per day quota exceeded"); error.status = 429; error.headers = new Headers({ "x-ratelimit-remaining-tokens-day": "0", "x-ratelimit-reset-tokens-day": "2h", "x-ratelimit-reset-requests": "12h" }); throw error; }
    return { choices: [{ message: { content: "Respuesta documentada." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://tpd-rpd-reset", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "tpd-reset", fuentes: sources } : source, groqClient: tokenLimited });
  const query = "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021";
  await runGroqWorkflow({ pregunta: query }); now += 2 * 60 * 60 * 1000 + 1; await runGroqWorkflow({ pregunta: query }); assert.equal(tokenCalls, 2);

  now += 10_000; let requestCalls = 0;
  const requestLimited: any = { chat: { completions: { create: async () => {
    requestCalls++;
    if (requestCalls === 1) { const error: any = new Error("daily requests per day quota exceeded"); error.status = 429; error.headers = new Headers({ "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2h", "x-ratelimit-reset-tokens-day": "12h" }); throw error; }
    return { choices: [{ message: { content: "Respuesta documentada." }, finish_reason: "stop" }], usage: {} };
  } } } };
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "rpd-reset-selection", fuentes: sources.map((item) => ({ ...item, url: "mock://rpd-reset-selection" })) } : source, groqClient: requestLimited });
  await runGroqWorkflow({ pregunta: query }); now += 2 * 60 * 60 * 1000 + 1; await runGroqWorkflow({ pregunta: query }); assert.equal(requestCalls, 2);
});

test("auditoría final: agotamiento diario sin Retry-After ni reset conserva 24 horas", async () => {
  now += 10_000; let providerCalls = 0;
  const limited: any = { chat: { completions: { create: async () => {
    providerCalls++;
    if (providerCalls === 1) { const error: any = new Error("daily requests per day quota exceeded"); error.status = 429; error.headers = new Headers({ "x-ratelimit-remaining-requests": "0" }); throw error; }
    return { choices: [{ message: { content: "La documentación está disponible." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://rpd-no-reset", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "rpd-no-reset", fuentes: sources } : source, groqClient: limited });
  const query = "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021";
  await runGroqWorkflow({ pregunta: query }); now += 23 * 60 * 60 * 1000; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 1);
  now += 2 * 60 * 60 * 1000; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 2);
});

test("v3 auditoría: cuota RPM prevalece sobre cabeceras diarias y usa el reset por minuto", async () => {
  now += 10_000; let providerCalls = 0;
  const limited: any = { chat: { completions: { create: async () => {
    providerCalls++;
    if (providerCalls === 1) { const error: any = new Error("requests per minute rate limit"); error.status = 429; error.headers = new Headers({ "retry-after": "5", "x-ratelimit-limit-requests-day": "1000", "x-ratelimit-remaining-requests-day": "0", "x-ratelimit-reset-requests-day": "24h", "x-ratelimit-remaining-requests-minute": "0", "x-ratelimit-reset-requests-minute": "20s" }); throw error; }
    return { choices: [{ message: { content: "Respuesta documentada." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-rpm-day-headers", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "rpm-day-headers", fuentes: sources } : source, groqClient: limited });
  const query = "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021";
  await runGroqWorkflow({ pregunta: query }); now += 19_000; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 1);
  now += 2_000; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 2);
});

test("v3 auditoría: Retry-After superior a 60 segundos no se recorta", async () => {
  now += 10_000; let providerCalls = 0;
  const limited: any = { chat: { completions: { create: async () => {
    providerCalls++; if (providerCalls === 1) { const error: any = new Error("rate limit per minute"); error.status = 429; error.headers = new Headers({ "retry-after": "120" }); throw error; }
    return { choices: [{ message: { content: "Respuesta documentada." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-retry-120", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "retry-120", fuentes: sources } : source, groqClient: limited });
  const query = "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021";
  await runGroqWorkflow({ pregunta: query }); now += 65_000; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 1);
  now += 56_000; await runGroqWorkflow({ pregunta: query }); assert.equal(providerCalls, 2);
});

test("v3 auditoría: cola Groq limita la espera y responde localmente cuando se satura", async () => {
  now += 10_000; let providerCalls = 0;
  const slow: any = { chat: { completions: { create: async () => {
    providerCalls++; await new Promise((resolve) => setTimeout(resolve, 250));
    return { choices: [{ message: { content: "Respuesta documentada." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-queue", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "queue-bounded", fuentes: sources } : source, groqClient: slow });
  const started = Date.now();
  const outcomes = await Promise.all(Array.from({ length: 10 }, (_, index) => runGroqWorkflow({ pregunta: `¿Qué regla aplica a movilidad docente caso ${index}? Decreto Acuerdo 533/2021` })));
  assert.ok(Date.now() - started < 2_500); assert.equal(outcomes.length, 10); assert.ok(outcomes.some((result) => result.origen === "local_rag_fallback"));
  assert.ok(providerCalls <= 9);
});

test("v3: reintenta una sola vez con backoff corto ante Retry-After breve", async () => {
  now += 10_000;
  let providerCalls = 0;
  const transientLimit: any = { chat: { completions: { create: async () => {
    providerCalls++;
    if (providerCalls === 1) { const error: any = new Error("rate limit"); error.status = 429; error.headers = new Headers({ "retry-after": "0.01" }); throw error; }
    return { choices: [{ message: { content: "La movilidad docente se rige por el fragmento recuperado." }, finish_reason: "stop" }], usage: {} };
  } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-retry", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "429-retry", fuentes: sources } : source, groqClient: transientLimit });
  const result = await runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" });
  assert.equal(providerCalls, 2); assert.equal(result.origen, "groq_rag");
});

test("v3: 404 de modelo no cambia el modelo y responde con fallback documental", async () => {
  now += 10_000;
  let providerCalls = 0;
  const missingModel: any = { chat: { completions: { create: async () => { providerCalls++; const error: any = new Error("model not found"); error.status = 404; throw error; } } } };
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-404", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "404", fuentes: sources } : source, groqClient: missingModel });
  const result = await runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" });
  assert.equal(providerCalls, 1); assert.equal(result.origen, "local_rag_fallback"); assert.match(result.respuesta, /cambios de Situación de Revista/); assert.doesNotMatch(result.respuesta, /llama-3\.1-8b-instant/);
});

test("v3: consulta simple mantiene contexto completo con presupuesto de tokens adaptativo", async () => {
  now += 10_000;
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-budget", activo: true }];
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "budget", fuentes: sources } : source, groqClient: mockClient });
  const before = requests.length;
  await runGroqWorkflow({ pregunta: "¿Qué regla documental aplica a la movilidad docente? Decreto Acuerdo 533/2021" });
  const request = requests[before]; const serialized = JSON.stringify(request.messages);
  const estimatedInputTokens = Math.ceil(request.messages.reduce((total: number, message: any) => total + String(message.content || "").length, 0) / 4);
  assert.ok(request.max_tokens <= 600); assert.ok(estimatedInputTokens <= 900); assert.ok(estimatedInputTokens + request.max_tokens <= 1500);
  assert.ok(Math.ceil(serialized.length / 4) < 1500); assert.match(serialized, /cambios de Situación de Revista/);
});

test("auditoría final: el reintento por respuesta incompleta cuenta entrada y salida en el presupuesto combinado", async () => {
  now += 10_000;
  const sources = [{ id: "movilidad_docente_decreto_533", dominio: "coberturas", referencia: "Decreto Acuerdo 533/2021 Catamarca", url: "mock://mobility-retry-budget", activo: true }];
  let providerCalls = 0;
  const incompleteThenComplete: any = { chat: { completions: { create: async (request: any) => {
    requests.push(request); providerCalls++;
    return providerCalls === 1
      ? { choices: [{ message: { content: "La norma dispone" }, finish_reason: "length" }], usage: {} }
      : { choices: [{ message: { content: "La documentación indica el cambio de situación de revista según el fragmento recuperado." }, finish_reason: "stop" }], usage: {} };
  } } } };
  setWorkflowTestDependencies({ now: () => now, fetchJson: async (url) => url === "mock://manifest" ? { version: "retry-budget", fuentes: sources } : source, groqClient: incompleteThenComplete });
  const before = requests.length;
  const result = await runGroqWorkflow({ pregunta: "Explicá la regla documental aplicable a la movilidad docente según el Decreto Acuerdo 533/2021" });
  const calls = requests.slice(before);
  const estimatedCombinedTokens = calls.reduce((total, request) => {
    const estimatedInput = Math.ceil(request.messages.reduce((sum: number, message: any) => sum + String(message.content || "").length, 0) / 4);
    return total + estimatedInput + request.max_tokens;
  }, 0);
  assert.equal(providerCalls, 2); assert.equal(calls.length, 2); assert.equal(result.origen, "groq_rag");
  assert.ok(estimatedCombinedTokens <= 7000, `estimated combined generation cost ${estimatedCombinedTokens} exceeded the per-request budget`);
});

test("Contrato HTTP: acepta el cuerpo previo, contexto opcional y los dominios nuevos", async () => {
  const { createServer } = await import("node:http");
  const { spawn } = await import("node:child_process");
  const docsServer = createServer((req,res) => {
    res.setHeader("Content-Type","application/json");
    if(req.url==="/manifest") res.end(JSON.stringify({version:"http-test",fuentes:[{id:"consultas_generales_sidca",dominio:"general",referencia:"Consultas generales SiDCa",url:`http://127.0.0.1:${docsPort}/consultas.json`,activo:true}]}));
    else if(req.url==="/consultas.json") res.end(JSON.stringify(consultasGenerales));
    else { res.statusCode=404; res.end("{}"); }
  });
  await new Promise<void>((resolve,reject)=>{docsServer.once("error",reject);docsServer.listen(0,"127.0.0.1",()=>resolve());});
  const docsPort=(docsServer.address() as any).port;
  const probe=createServer(); await new Promise<void>((resolve,reject)=>{probe.once("error",reject);probe.listen(0,"127.0.0.1",()=>resolve());}); const apiPort=(probe.address() as any).port; await new Promise<void>(resolve=>probe.close(()=>resolve()));
  const apiBase=`http://127.0.0.1:${apiPort}`; let childOutput="";
  const child=spawn(process.execPath,["--import","tsx","src/server.ts"],{cwd:process.cwd(),env:{...process.env,PORT:String(apiPort),GROQ_API_KEY:"",SIDCA_DOCS_MANIFEST_URL:`http://127.0.0.1:${docsPort}/manifest`},stdio:["ignore","pipe","pipe"]});
  child.stdout.on("data",chunk=>{childOutput+=String(chunk);}); child.stderr.on("data",chunk=>{childOutput+=String(chunk);});
  try {
    let ready=false;
    // El servidor TypeScript puede tardar más en iniciar bajo carga de CI.
    for(let attempt=0;attempt<180;attempt++){
      if(child.exitCode!==null) throw new Error(`server exited before readiness: ${childOutput}`);
      try { await fetch(`${apiBase}/api/chatbot/query`); ready=true; break; } catch { await new Promise(resolve=>setTimeout(resolve,100)); }
    }
    assert.equal(ready,true,`server did not become ready: ${childOutput}`);
    const post=async(body:unknown)=>fetch(`${apiBase}/api/chatbot/query`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const legacy=await post({pregunta:"¿Cómo me afilio al sindicato?"}); const legacyBody=await legacy.json() as any;
    assert.equal(legacy.status,200); for(const key of ["ok","tipo","dominio","origen","consulta","consultaNormalizada","respuesta","articulos","referencias","busqueda","conversationId"]) assert.ok(key in legacyBody,`missing response field ${key}`);
    const withContext=await post({pregunta:"¿Dónde consulto por afiliación?",contextoConversacional:"La conversación trata de consultas generales SiDCa."}); assert.equal(withContext.status,200);
    for(const domain of ["nomenclador","sumarios","educacion_nacional","educacion_provincial","educacion_privada","educacion_tecnico_profesional"]){const response=await post({pregunta:"consulta de compatibilidad",dominio:domain});assert.equal(response.status,200,`domain ${domain} rejected`);const body=await response.json() as any;assert.equal(body.dominio,domain);}
    const invalid=await post({pregunta:"x"}); const invalidBody=await invalid.json() as any; assert.equal(invalid.status,400); assert.equal(invalidBody.status,400); for(const key of ["ok","tipo","dominio","origen","consulta","consultaNormalizada","respuesta","articulos","referencias","busqueda","conversationId"]) assert.ok(key in invalidBody,`missing error response field ${key}`);
  } finally {
    child.kill(); await new Promise<void>(resolve=>{if(child.exitCode!==null)resolve();else{const timer=setTimeout(resolve,2000);child.once("close",()=>{clearTimeout(timer);resolve();});}});
    await new Promise<void>(resolve=>docsServer.close(()=>resolve()));
  }
});
