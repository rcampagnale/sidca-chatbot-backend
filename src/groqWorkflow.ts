import OpenAI from "openai";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { chunkMatchesNormativeReference, chunkNormativeReferenceRole, parseNormativeReferences, rankNormative, type RagChunk } from "./ragCore.js";

export type DominioBackend =
  | "licencias"
  | "estatuto"
  | "general"
  | "coberturas"
  | "servicios"
  | "nomenclador"
  | "sumarios"
  | "educacion_nacional"
  | "educacion_provincial"
  | "educacion_privada"
  | "educacion_tecnico_profesional";

export type ChatbotQueryInput = {
  pregunta: string;
  dominio?: DominioBackend;
  maxResults?: number;
  contextoConversacional?: string;
};

export type SearchHit = {
  filename?: string;
  score?: number;
  text?: string;
};

export type BackendArticulo = {
  capitulo?: string;
  titulo_capitulo?: string;
  articulo?: number | string;
  titulo_articulo?: string;
  texto?: string;
  resumen?: string | null;
  fuente?: string;
  otorgante?: string;
  interviniente?: string;
  seccion?: string;
  nivel?: string;
  tipo?: string;
  [key: string]: unknown;
};

export type BackendServiceContact = {
  area?: string;
  whatsapp?: string;
  url?: string;
};

export type ChatbotWorkflowOutput = {
  ok: boolean;
  tipo: string;
  dominio: DominioBackend;
  origen: string;
  consulta: string;
  consultaNormalizada: string;
  respuesta: string;
  articulos: BackendArticulo[];
  referencias: string[];
  busqueda: SearchHit[];
  conversationId: string | null;
  asesoramientoGremial?: BackendServiceContact;
  error?: string;
};

type SourceConfig = {
  id?: string;
  dominio: DominioBackend;
  source: string;
  filename: string;
  referencia: string;
  norma?: string;
};

type LocalChunkKind = "articulo" | "resumen" | "documento";

type LocalChunk = {
  id: string;
  kind: LocalChunkKind;
  dominio: DominioBackend;
  filename: string;
  source: string;
  referencia: string;
  articulo?: string;
  articleRefs: string[];
  titulo?: string;
  descripcion?: string;
  otorgante?: string;
  interviniente?: string;
  seccion?: string;
  nivel?: string;
  tipo?: string;
  norma?: string;
  sourceId?: string;
  metadata?: Record<string, unknown>;
  text: string;
  raw?: unknown;
};

type QueryExpansion = {
  dominio?: DominioBackend;
  triggers: string[];
  terms: string[];
  preferredArticles?: string[];
};

const NO_ENCONTRADO =
  "No encontré fragmentos suficientes en la base cargada para responder con precisión a esta consulta.";

const SERVICIO_NO_DISPONIBLE = "Servicio no disponible por el momento.";

const DEFAULT_LICENCIAS_URL =
  "https://raw.githubusercontent.com/rcampagnale/sidca-chatbot-docs/main/regimen_licencias_docentes.json";

const DEFAULT_ESTATUTO_URL =
  "https://raw.githubusercontent.com/rcampagnale/sidca-chatbot-docs/main/texto_provincial_para_firestore.json";

const DEFAULT_GENERAL_URL =
  "https://raw.githubusercontent.com/rcampagnale/sidca-chatbot-docs/main/consultas_generales.json";

const DEFAULT_COBERTURAS_URL =
  "https://raw.githubusercontent.com/rcampagnale/sidca-chatbot-docs/main/decreto_636_coberturas_actualizado_res3335.json";

const DEFAULT_SERVICIOS_URL =
  "https://raw.githubusercontent.com/rcampagnale/sidca-chatbot-docs/main/servicios_sidca_app.json";

const DEFAULT_MANIFEST_URL =
  "https://raw.githubusercontent.com/rcampagnale/sidca-chatbot-docs/main/fuentes_chatbot.json";

type ManifestFuente = {
  id?: string;
  dominio?: string;
  nombre?: string;
  referencia?: string;
  url?: string;
  activo?: boolean;
};

type SourcesManifest = {
  version?: string;
  actualizado?: string;
  descripcion?: string;
  fuentes?: ManifestFuente[];
};

let cachedChunks: LocalChunk[] | null = null;
let cachedAt = 0;
let cachedChunksComplete: LocalChunk[] | null = null;
let cachedChunksVersion = "";
let loadingChunksPromise: Promise<LocalChunk[]> | null = null;
let cachedSourceConfigs: SourceConfig[] | null = null;
let cachedInactiveSourceLabels: string[] = [];
let cachedManifestSources: ManifestFuente[] = [];
let cachedSourceLoadStatus = new Map<string, boolean>();
const SOURCE_LOAD_CONCURRENCY = 4;
// El enfriamiento y la cola viven en memoria por instancia de Cloud Run; no representan una cuota global.
const GROQ_MAX_QUEUED_REQUESTS = 8;
const GROQ_QUEUE_WAIT_TIMEOUT_MS = 1500;
// Presupuesto estimado local: 1.000 tokens de margen sobre el TPM observado de 8.000.
const GROQ_ESTIMATED_TPM_BUDGET = 7000;
const RESPONSE_CACHE_TTL_MS = 24 * 60 * 60 * 1000;
const RESPONSE_CACHE_MAX_ENTRIES = 500;

type CachedChatbotResponse = {
  expiresAt: number;
  response: ChatbotWorkflowOutput;
};

const responseCache = new Map<string, CachedChatbotResponse>();
type WorkflowTestDependencies = { fetchJson?: (url: string) => Promise<unknown>; now?: () => number; groqClient?: OpenAI | null };
let workflowTestDependencies: WorkflowTestDependencies = {};
let groqCooldownUntil = 0;
let groqCooldownReason = "";
let groqQueue: Promise<void> = Promise.resolve();
let groqQueueDepth = 0;
export function setWorkflowTestDependencies(dependencies: WorkflowTestDependencies = {}): void {
  workflowTestDependencies = dependencies;
  cachedChunks = null; cachedChunksComplete = null; cachedAt = 0; cachedChunksVersion = ""; loadingChunksPromise = null; cachedSourceConfigs = null; cachedInactiveSourceLabels = []; cachedManifestSources = []; cachedSourceLoadStatus = new Map(); responseCache.clear();
  groqCooldownUntil = 0; groqCooldownReason = ""; groqQueue = Promise.resolve(); groqQueueDepth = 0;
}
export function updateWorkflowTestDependencies(dependencies: WorkflowTestDependencies = {}): void {
  workflowTestDependencies = { ...workflowTestDependencies, ...dependencies };
}
const workflowNow = () => workflowTestDependencies.now?.() ?? Date.now();

const STOPWORDS = new Set([
  "para",
  "como",
  "cuando",
  "donde",
  "desde",
  "hasta",
  "sobre",
  "tengo",
  "quiero",
  "necesito",
  "consulta",
  "docente",
  "docentes",
  "licencia",
  "licencias",
  "justificacion",
  "justificaciones",
  "franquicia",
  "franquicias",
  "articulo",
  "articulos",
  "catamarca",
  "provincia",
  "provincial",
  "sidca",
  "cual",
  "cuanto",
  "cuantos",
  "cuanta",
  "cuantas",
  "debo",
  "puedo",
  "hacer",
  "tiene",
  "esta",
  "este",
  "estos",
  "estas",
  "ella",
  "ellos",
  "ellas",
  "usted",
  "ustedes",
  "ante",
  "bajo",
  "entre",
  "pero",
  "porque",
  "saber",
  "dice",
  "segun",
  "corresponde",
]);

const QUERY_EXPANSIONS: QueryExpansion[] = [
  {
    dominio: "licencias",
    triggers: ["licencia anual", "descanso anual", "vacaciones", "receso"],
    terms: ["licencia anual ordinaria descanso anual receso calendario escolar"],
    preferredArticles: ["12", "13", "14"],
  },
  {
    dominio: "licencias",
    triggers: [
      "corto tratamiento",
      "lesiones de corto tratamiento",
      "afecciones de corto tratamiento",
      "licencia corto tratamiento",
      "licencia por corto tratamiento",
      "enfermedad comun",
      "enfermedad común",
      "afeccion comun",
      "afección común",
      "gripe",
      "resfrio",
      "resfrío",
      "fiebre",
      "febricula",
      "febrícula",
      "enfermedad",
      "enfermo",
      "enferma",
      "afeccion",
      "afección",
      "lesion",
      "lesión",
      "medico",
      "médico",
      "reposo medico",
      "reposo médico",
      "certificado medico",
      "certificado médico",
      "operacion menor",
      "operación menor",
    ],
    terms: [
      "afecciones de corto tratamiento enfermedad comun gripe resfrio fiebre reposo medico certificado medico operaciones quirurgicas menores veinticinco dias",
    ],
    preferredArticles: ["16", "17"],
  },
  {
    dominio: "licencias",
    triggers: [
      "enfermedad hora",
      "me retire enfermo",
      "retirarme enfermo",
      "me enferme",
      "me enfermo",
      "retirarme por enfermedad",
      "en hora de labor",
      "mientras estaba trabajando",
      "same",
      "guardia",
    ],
    terms: ["enfermedades en hora de labor certificado medico guardia same"],
    preferredArticles: ["18"],
  },
  {
    dominio: "licencias",
    triggers: [
      "accidente de trabajo",
      "art",
      "enfermedad profesional",
      "riesgo de trabajo",
    ],
    terms: [
      "accidente de trabajo enfermedades profesionales ley riesgo de trabajo autoseguro",
    ],
    preferredArticles: ["19"],
  },
  {
    dominio: "licencias",
    triggers: [
      "largo tratamiento",
      "enfermedad de largo tratamiento",
      "tratamiento prolongado",
      "enfermedad prolongada",
      "afeccion prolongada",
      "reposo prolongado",
      "varios meses",
      "enfermedad grave",
      "junta medica",
      "junta médica",
      "complejo diagnostico",
      "complejo diagnóstico",
    ],
    terms: [
      "afecciones lesiones largo tratamiento tratamiento prolongado enfermedad prolongada reposo prolongado varios meses junta medica un año seis meses haberes",
    ],
    preferredArticles: ["20", "21", "22"],
  },
  {
    dominio: "licencias",
    triggers: [
      "incapacidad",
      "jubilacion por invalidez",
      "incapacidad permanente",
    ],
    terms: [
      "incapacidad total permanente parcial transitoria jubilacion por invalidez",
    ],
    preferredArticles: ["23", "24"],
  },
  {
    dominio: "licencias",
    triggers: [
      "cambio de funciones",
      "cambio de tareas",
      "cft",
      "cfd",
      "reduccion aptitud",
      "reducción aptitud",
    ],
    terms: [
      "cambio de funciones temporal definitivo reduccion aptitud laboral junta medica",
    ],
    preferredArticles: ["25"],
  },
  {
    dominio: "licencias",
    triggers: ["violencia de genero", "violencia género", "violencia"],
    terms: ["violencia de genero reduccion jornada reordenacion tiempo trabajo"],
    preferredArticles: ["26"],
  },
  {
    dominio: "licencias",
    triggers: [
      "maternidad",
      "embarazo",
      "parto",
      "prenatal",
      "postnatal",
      "prematuro",
      "mama",
      "mamá",
      "mam",
      "soy mama",
      "soy mamá",
      "soy mam",
      "madre",
      "voy a ser mama",
      "voy a ser mamá",
      "voy a ser mam",
      "estoy embarazada",
      "licencia para madre",
      "licencia por ser mama",
      "licencia por ser mamá",
    ],
    terms: [
      "maternidad embarazo parto nacimiento multiple prematuro defuncion fetal ciento veinte dias articulo 27",
    ],
    preferredArticles: ["27"],
  },
  {
    dominio: "licencias",
    triggers: [
      "hijos menores",
      "hijo menor",
      "conyuge fallezca",
      "conviviente fallezca",
    ],
    terms: ["atencion hijos menores conyuge conviviente fallezca diez años"],
    preferredArticles: ["28"],
  },
  {
    dominio: "licencias",
    triggers: ["adopcion", "adopción", "tenencia", "guarda"],
    terms: ["tenencia fines de adopcion certificado tenencia provisoria sentencia"],
    preferredArticles: ["29"],
  },
  {
    dominio: "licencias",
    triggers: [
      "grupo familiar",
      "familiar enfermo",
      "familiar accidentado",
      "atencion familiar",
      "atención familiar",
      "madre enferma",
      "padre enfermo",
      "hijo enfermo",
    ],
    terms: [
      "atencion grupo familiar cuidado familiar asistencia personal madre padre hijo enfermo accidentado quince dias cuarenta cinco dias con goce haberes",
    ],
    preferredArticles: ["30"],
  },
  {
    dominio: "licencias",
    triggers: ["matrimonio", "casamiento", "casarme", "enlace"],
    terms: ["matrimonio docente quince dias corridos partida registro civil"],
    preferredArticles: ["31"],
  },
  {
    dominio: "licencias",
    triggers: ["aislamiento", "epidemia", "pandemia"],
    terms: ["aislamiento epidemia pandemia cuarenta dias acto administrativo"],
    preferredArticles: ["32"],
  },
  {
    dominio: "licencias",
    triggers: [
      "persona disfuncionada",
      "discapacidad",
      "discapacitada",
      "persona con discapacidad",
    ],
    terms: ["atencion persona disfuncionada ley 4793 normas complementarias"],
    preferredArticles: ["33"],
  },
  {
    dominio: "licencias",
    triggers: [
      "examen",
      "examenes",
      "exámenes",
      "rendir",
      "mesa examinadora",
    ],
    terms: [
      "estudios examenes practicas rendir examen finales nivel superior universitario postgrado treinta dias cinco dias articulo 35",
    ],
    preferredArticles: ["35"],
  },
  {
    dominio: "licencias",
    triggers: [
      "practica",
      "práctica",
      "practicas",
      "prácticas",
      "practica obligatoria",
    ],
    terms: [
      "practicas obligatorias planes de estudios institutos superiores quince dias cinco dias superposicion horaria",
    ],
    preferredArticles: ["36"],
  },
  {
    dominio: "licencias",
    triggers: [
      "postgrado",
      "post-grado",
      "investigacion",
      "investigación",
      "estudios en el extranjero",
      "beca",
    ],
    terms: [
      "estudios investigaciones post grado trabajos cientificos tecnicos un año prorroga",
    ],
    preferredArticles: ["37"],
  },
  {
    dominio: "licencias",
    triggers: [
      "actividad educativa",
      "cientifica",
      "científica",
      "cultural",
      "tecnologica",
      "tecnológica",
    ],
    terms: [
      "actividades interes educativo cientifico cultural tecnologico representen provincia pais oficial",
    ],
    preferredArticles: ["38"],
  },
  {
    dominio: "licencias",
    triggers: ["deporte", "deportiva", "deportivas", "actividad deportiva"],
    terms: ["actividades deportivas no rentadas representacion deportiva"],
    preferredArticles: ["39"],
  },
  {
    dominio: "licencias",
    triggers: [
      "representacion gremial",
      "representación gremial",
      "mandato gremial",
      "gremio",
      "sindicato",
    ],
    terms: [
      "representacion gremial entidad personeria gremial mandato funcion representacion",
    ],
    preferredArticles: ["40"],
  },
  {
    dominio: "licencias",
    triggers: [
      "capacitacion",
      "capacitación",
      "capacitaciones",
      "capacitaci",
      "capacitac",
      "perfeccionamiento",
      "perfeccion",
      "curso",
      "cursos",
      "congreso",
      "congresos",
      "taller",
      "talleres",
      "jornada",
      "jornadas",
      "conferencia",
      "conferencias",
      "simposio",
      "simposios",
      "actualizacion profesional",
      "actualización profesional",
    ],
    terms: [
      "capacitacion perfeccionamiento docente talleres congresos cursos conferencias simposios actividad cultural auspicio oficial diez dias habiles cinco dias anticipacion articulo 41",
    ],
    preferredArticles: ["41"],
  },
  {
    dominio: "licencias",
    triggers: ["candidato", "candidatura", "elecciones", "cargo electivo"],
    terms: ["candidatura cargos electivos oficializacion candidatura acto comicial"],
    preferredArticles: ["42"],
  },
  {
    dominio: "licencias",
    triggers: ["cargo electivo", "funciones superiores", "gobierno"],
    terms: ["ejercicio cargos electivos funciones superiores gobierno reintegrarse cinco dias"],
    preferredArticles: ["43"],
  },
  {
    dominio: "licencias",
    triggers: [
      "mayor jerarquia",
      "mayor jerarquía",
      "cargo mayor",
      "incompatibilidad",
    ],
    terms: ["cargo mayor jerarquia incompatibilidad sin goce sueldo quince dias cese"],
    preferredArticles: ["44"],
  },
  {
    dominio: "licencias",
    triggers: ["asuntos particulares", "sin goce", "particular"],
    terms: ["asuntos particulares comun especial seis meses decenio sin goce haberes"],
    preferredArticles: ["45"],
  },
  {
    dominio: "licencias",
    triggers: [
      "acompañar conyuge",
      "acompañar cónyuge",
      "conyuge",
      "cónyuge",
      "concubino",
      "conviviente",
      "mision oficial",
      "misión oficial",
    ],
    terms: [
      "acompañar conyuge concubino conviviente mision oficial extranjero cien kilometros",
    ],
    preferredArticles: ["46"],
  },
  {
    dominio: "licencias",
    triggers: [
      "fallecimiento",
      "duelo",
      "fallecio",
      "murio",
      "murió",
      "muerte",
      "sepelio",
    ],
    terms: [
      "fallecimiento duelo conyuge padres hijos hermanos abuelos nietos suegros sepelio",
    ],
    preferredArticles: ["48"],
  },
  {
    dominio: "licencias",
    triggers: [
      "climatica",
      "climaticas",
      "climática",
      "climáticas",
      "climtica",
      "climticas",
      "clim",
      "clima",
      "lluvia",
      "temporal",
      "tormenta",
      "meteorologico",
      "meteorologicos",
      "meteorológica",
      "meteorológicas",
      "caso fortuito",
      "inundacion",
      "inundación",
      "crecida",
      "corte de camino",
      "imposibilidad material",
      "acceso interrumpido",
      "fenomeno meteorologico",
      "fenómeno meteorológico",
      "fuerza mayor",
      "razones climaticas",
      "razones climáticas",
    ],
    terms: [
      "razones extraordinarias fenomenos meteorologicos fuerza mayor caso fortuito inundacion crecida corte de camino imposibilidad material acceso interrumpido inasistencia justificacion articulo 49",
    ],
    preferredArticles: ["49"],
  },
  {
    dominio: "licencias",
    triggers: [
      "donacion de sangre",
      "donación de sangre",
      "donar sangre",
      "sangre",
    ],
    terms: ["donacion de sangre un dia goce haberes comprobante"],
    preferredArticles: ["50"],
  },
  {
    dominio: "licencias",
    triggers: [
      "donacion de organos",
      "donación de órganos",
      "donar organos",
      "órganos",
      "organos",
    ],
    terms: ["donacion de organos junta medica goce integro haberes"],
    preferredArticles: ["51"],
  },
  {
    dominio: "licencias",
    triggers: [
      "razones particulares",
      "razones especiales",
      "particulares",
      "dia particular",
    ],
    terms: [
      "razones especiales particulares veinticuatro horas dos dias mes cinco dias año",
    ],
    preferredArticles: ["52"],
  },
  {
    dominio: "licencias",
    triggers: [
      "superposicion horaria",
      "superposición horaria",
      "superposicin horaria",
      "superposici horaria",
      "superposicion de horarios",
      "superposición de horarios",
      "superposicin de horarios",
      "superposici de horarios",
      "licencia por superposicion",
      "licencia por superposición",
      "licencia por superposicin",
      "licencia por superposici",
      "existe alguna licencia por superposicion",
      "existe alguna licencia por superposición",
      "existe alguna licencia por superposicin",
      "existe alguna licencia por superposici",
      "dos escuelas",
    ],
    terms: [
      "superposicion horarios actos clases tribunales examinadores reuniones orden prelacion",
    ],
    preferredArticles: ["53", "54"],
  },
  {
    dominio: "licencias",
    triggers: ["festividad religiosa", "religiosa", "religiosas", "credo"],
    terms: [
      "festividades religiosas credos no catolicos cinco dias certificado autoridad religiosa",
    ],
    preferredArticles: ["55"],
  },
  {
    dominio: "licencias",
    triggers: [
      "comision de servicios",
      "comisión de servicios",
      "salida didactica",
      "salida didáctica",
      "excursion",
      "excursión",
      "viaje alumnos",
    ],
    terms: [
      "comision servicios salidas didacticas excursiones paseos viajes alumnos mision oficial",
    ],
    preferredArticles: ["56"],
  },
  {
    dominio: "licencias",
    triggers: [
      "horario estudiante",
      "horarios para estudiantes",
      "estudiante",
      "estudiar",
    ],
    terms: [
      "horario para estudiantes establecimiento oficial reposicion horaria reduccion dos horas",
    ],
    preferredArticles: ["58"],
  },
  {
    dominio: "licencias",
    triggers: ["lactancia", "lactante", "amamantar", "madre lactante"],
    terms: [
      "reduccion horaria docentes madres lactantes dos descansos media hora una hora diaria 360 dias",
    ],
    preferredArticles: ["59"],
  },
  {
    dominio: "licencias",
    triggers: [
      "citacion",
      "citación",
      "citaciones",
      "tramite personal",
      "trámite personal",
      "tribunal",
    ],
    terms: [
      "citaciones tramites personales obligatorios tribunales organismos constancia dos dias",
    ],
    preferredArticles: ["60"],
  },
  {
    dominio: "licencias",
    triggers: [
      "delegado gremial",
      "delegados gremiales",
      "delegado escolar",
      "congresal",
    ],
    terms: [
      "delegados gremiales franquicia ocho horas dos dias mensuales congresales",
    ],
    preferredArticles: ["61"],
  },
  {
    dominio: "licencias",
    triggers: [
      "llegue tarde",
      "llego tarde",
      "tardanza",
      "puntualidad",
      "falta de puntualidad",
    ],
    terms: [
      "falta de puntualidad tardanza diez minutos sancion apercibimiento suspension",
    ],
    preferredArticles: ["78", "83"],
  },
  {
    dominio: "licencias",
    triggers: [
      "falto 6 dias",
      "falto 6 días",
      "falte 6 dias",
      "falté 6 días",
      "6 dias sin justificar",
      "6 días sin justificar",
      "seis dias sin justificar",
      "seis días sin justificar",
      "no justifico",
      "no justifique",
      "no justifiqué",
      "sin justificar",
      "inasistencias sin justificar",
      "faltas sin justificar",
      "inasistencias injustificadas",
      "abandono de servicio",
    ],
    terms: [
      "abandono de servicio cinco dias laborales consecutivos diez dias año calendario ausencia injustificada sanciones descuento remuneracion articulo 80 articulo 84 articulo 85 articulo 86",
    ],
    preferredArticles: ["85", "86", "80", "84"],
  },
  {
    dominio: "licencias",
    triggers: [
      "inasistencia injustificada",
      "ausencia injustificada",
      "falta injustificada",
      "descuento",
    ],
    terms: [
      "ausencia injustificada descuento remuneracion sanciones apercibimiento suspension",
    ],
    preferredArticles: ["80", "84"],
  },
  {
    dominio: "licencias",
    triggers: ["abandono de servicio", "abandono", "no fui a trabajar"],
    terms: [
      "abandono de servicio cinco dias laborales consecutivos diez dias año calendario",
    ],
    preferredArticles: ["85", "86"],
  },
  {
    dominio: "licencias",
    triggers: ["libreta medica", "libreta médica"],
    terms: ["libreta medica docente obligatoria reconocimiento medico licencia"],
    preferredArticles: ["70"],
  },
  {
    dominio: "licencias",
    triggers: [
      "solicitud",
      "presentar licencia",
      "plazo",
      "plazos",
      "pedir licencia",
    ],
    terms: [
      "presentacion solicitud licencia plazos veinticuatro horas tres dias laborables",
    ],
    preferredArticles: ["71"],
  },
  {
    dominio: "licencias",
    triggers: [
      "certificado medico",
      "certificado médico",
      "reconocimiento medico",
      "alta medica",
    ],
    terms: [
      "certificacion estado sanitario certificado medico direccion control reconocimiento medicos",
    ],
    preferredArticles: ["72", "73", "74", "75", "76"],
  },

  {
    dominio: "coberturas",
    triggers: [
      "cobertura",
      "coberturas",
      "asamblea",
      "asambleas",
      "quiero saber de las asambleas",
      "sistema de asamblea",
      "asamblea publica",
      "asamblea pública",
    ],
    terms: [
      "sistema asamblea publica coberturas cargos horas catedras interinos suplentes decreto 636",
    ],
    preferredArticles: ["Decreto Artículo 1", "Decreto Artículo 2", "ANEXO I Punto 1", "ANEXO II Punto 1"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "procedimiento de asamblea",
      "procedimiento asamblea",
      "como es el procedimiento de asamblea",
      "cómo es el procedimiento de asamblea",
      "procedimiento para cobertura",
      "procedimiento de cobertura",
      "cobertura de cargos y horas catedra",
      "cobertura de cargos y horas cátedra",
      "asamblea ordinaria procedimiento",
      "solicitud de cobertura",
      "pedido de cobertura",
    ],
    terms: [
      "asamblea ordinaria solicitud cobertura vacantes suplencias publicacion escuelas cabecera formulario unico asamblea cargos horas catedras directivos direcciones nivel",
    ],
    preferredArticles: ["ANEXO II Punto 9", "ANEXO I Punto 11", "ANEXO II Punto 1", "ANEXO I Punto 1"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "cabecera cero",
      "cabecera 0",
      "que es cabecera cero",
      "qué es cabecera cero",
      "cargo desierto",
      "cargos desiertos",
      "asamblea desierta",
      "asambleas desiertas",
    ],
    terms: [
      "cabecera cero cargos quedaron desiertos despues de dos asambleas ordinarias orden titulo docente titulo habilitante titulo supletorio estudiantes avanzados",
    ],
    preferredArticles: ["ANEXO I Punto 12", "ANEXO II Punto 10"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "cabecera cero secundaria",
      "cabecera 0 secundaria",
      "cabecera cero nivel secundario",
      "cabecera cero en secundaria",
      "horas catedra cabecera cero",
      "horas cátedra cabecera cero",
    ],
    terms: [
      "anexo ii punto 10 cabecera cero secundaria cargos horas catedra desiertos dos asambleas ordinarias",
    ],
    preferredArticles: ["ANEXO II Punto 10"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "cabecera cero primaria",
      "cabecera cero inicial",
      "cabecera cero nivel primario",
      "cabecera cero nivel inicial",
    ],
    terms: [
      "anexo i punto 12 cabecera cero inicial primaria cargos desiertos dos asambleas ordinarias",
    ],
    preferredArticles: ["ANEXO I Punto 12"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "documentacion para tomar cargo",
      "documentación para tomar cargo",
      "documentacion necesito",
      "documentación necesito",
      "que documentacion necesito",
      "qué documentación necesito",
      "fua",
      "formulario unico de alta",
      "formulario único de alta",
      "declaracion jurada de cargos",
      "declaración jurada de cargos",
    ],
    terms: [
      "documentacion alta formulario unico alta fua declaracion jurada cargos documento identidad legajo electronico cese licencia",
    ],
    preferredArticles: ["ANEXO I Punto 20", "ANEXO II Punto 15"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "no me presento a destino",
      "no presentarse a destino",
      "no se presento",
      "no se presentó",
      "despues de tomar un cargo",
      "después de tomar un cargo",
      "inhabilitacion",
      "inhabilitación",
      "perder derecho a optar",
    ],
    terms: [
      "no presentarse destino pierde derecho optar resto ciclo lectivo inhabilitacion sancion",
    ],
    preferredArticles: ["ANEXO I Punto 15", "ANEXO II Punto 13"],
  },
  {
    dominio: "coberturas",
    triggers: [
      "como se cubren horas catedra",
      "cómo se cubren horas cátedra",
      "horas catedra secundaria",
      "horas cátedra secundaria",
      "cobertura horas catedra",
      "cobertura horas cátedra",
    ],
    terms: [
      "anexo ii secundaria cobertura cargos horas catedras interino suplente lom titulo docente habilitante",
    ],
    preferredArticles: ["ANEXO II Punto 1", "ANEXO II Punto 8", "ANEXO II Punto 9"],
  },

  {
    dominio: "estatuto",
    triggers: ["estabilidad", "estable", "titularidad"],
    terms: [
      "estabilidad cargo categoria jerarquia ubicacion buena conducta capacidad psicofisica domicilio real",
    ],
    preferredArticles: ["6", "21", "173"],
  },
  {
    dominio: "estatuto",
    triggers: ["derechos", "derecho docente"],
    terms: [
      "derechos docente estabilidad remuneracion ascenso traslado defensa agremiacion licencia",
    ],
    preferredArticles: ["6"],
  },
  {
    dominio: "estatuto",
    triggers: ["deberes", "obligaciones"],
    terms: [
      "deberes personal docente dignidad eficiencia lealtad conducta jurisdiccion tecnica administrativa",
    ],
    preferredArticles: ["5"],
  },
  {
    dominio: "estatuto",
    triggers: ["ingreso", "ingresar", "condiciones", "titulo", "título"],
    terms: [
      "ingreso docencia condiciones titulo docente capacidad fisica moral domicilio real concurso",
    ],
    preferredArticles: ["12", "13", "14", "18"],
  },
  {
    dominio: "estatuto",
    triggers: [
      "junta",
      "clasificacion",
      "clasificación",
      "orden de merito",
      "orden de mérito",
    ],
    terms: [
      "juntas clasificacion orden merito antecedentes aspirantes ingreso interinatos suplencias",
    ],
    preferredArticles: ["9", "10", "11"],
  },
  {
    dominio: "estatuto",
    triggers: ["ascenso", "ascensos", "concurso"],
    terms: [
      "ascensos concurso titulos antecedentes oposicion jerarquia categoria ubicacion",
    ],
    preferredArticles: [
      "26",
      "27",
      "28",
      "29",
      "30",
      "31",
      "32",
      "33",
      "34",
      "35",
    ],
  },
  {
    dominio: "estatuto",
    triggers: ["permuta", "traslado", "traslados"],
    terms: [
      "permutas traslados cambio destino razones salud nucleo familiar disponibilidad vacantes",
    ],
    preferredArticles: ["37", "38", "39", "40", "41", "45"],
  },
  {
    dominio: "estatuto",
    triggers: [
      "remuneracion",
      "remuneración",
      "sueldo",
      "bonificacion",
      "bonificación",
      "antiguedad",
      "antigüedad",
    ],
    terms: [
      "remuneraciones asignacion cargo bonificacion antiguedad ubicacion funcion diferenciada",
    ],
    preferredArticles: ["46", "47", "48", "49", "50", "51", "52"],
  },
  {
    dominio: "estatuto",
    triggers: [
      "disciplina",
      "sancion",
      "sanción",
      "sumario",
      "cesantia",
      "cesantía",
      "exoneracion",
    ],
    terms: [
      "disciplina sanciones sumario amonestacion apercibimiento suspension cesantia exoneracion",
    ],
    preferredArticles: ["61", "62", "63", "64", "65", "66", "67", "68", "69"],
  },
  {
    dominio: "estatuto",
    triggers: ["tribunal de disciplina", "tribunales de disciplina"],
    terms: [
      "tribunal disciplina miembros docentes actividad votacion directa secreta requisitos",
    ],
    preferredArticles: ["70", "71"],
  },
  {
    dominio: "estatuto",
    triggers: [
      "interino",
      "interinos",
      "suplente",
      "suplentes",
      "suplencia",
      "interinato",
    ],
    terms: [
      "interinatos suplencias designacion orden merito aspirantes lista junta clasificacion",
    ],
    preferredArticles: [
      "94",
      "95",
      "96",
      "97",
      "98",
      "99",
      "114",
      "115",
      "116",
      "117",
    ],
  },
];

function getEnv(name: string): string {
  return process.env[name]?.trim() || "";
}

function normalizeText(str: string): string {
  return (str || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/�/g, "")
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

type ParsedQuestion = {
  main: string;
  situation: string;
  effectiveQuestion: string;
  options: Array<{ label: string; text: string }>;
  optionsText: string;
  selectionMode: "single_or_unspecified" | "multiple";
};

function parseQuestionStructure(question: string): ParsedQuestion {
  const source = String(question || "").replace(/\r\n?/g, "\n");
  const markers: Array<{ label: string; index: number; contentIndex: number }> = [];
  const optionMarker = /(?:^|(?<=\s))(?:\(([A-Ea-e])\)|([A-Ea-e])[).:\-])[\t ]+/g;
  let match: RegExpExecArray | null;
  while ((match = optionMarker.exec(source)) !== null) {
    const label = (match[1] || match[2] || "").toUpperCase();
    const contentIndex = optionMarker.lastIndex;
    markers.push({ label, index: contentIndex - match[0].length, contentIndex });
  }

  const mainCandidate = markers.length ? source.slice(0, markers[0].index).trim() : source.trim();
  const lowerCaseLabels = markers.some((marker) => {
    const raw = source.slice(marker.index, marker.contentIndex).match(/[a-e]/i)?.[0] || "";
    return raw !== raw.toUpperCase();
  });
  const hasQuizCue = /\b(?:seleccion(?:e|a|ar)|marque|indique)\b|opciones? correctas?/i.test(mainCandidate);
  const asksQuestion = /\?/.test(mainCandidate);
  const labels = markers.map((marker) => marker.label);
  const uniqueLabels = new Set(labels).size === labels.length;
  const looksLikeOptions = markers.length >= 2 && uniqueLabels
    && (asksQuestion || hasQuizCue)
    && (!lowerCaseLabels || hasQuizCue || !/\b(?:art[ií]culos?|arts?)\s*\d+\b/i.test(mainCandidate));
  if (!looksLikeOptions) {
    const parts = mainCandidate.split(/(?<=[?])\s+/);
    const effectiveQuestion = parts.at(-1) || mainCandidate;
    return { main: source.trim(), situation: parts.slice(0, -1).join(" ").trim(), effectiveQuestion,
      options: [], optionsText: "", selectionMode: "single_or_unspecified" };
  }

  const options = markers.map((marker, index) => ({
    label: marker.label,
    text: source.slice(marker.contentIndex, markers[index + 1]?.index ?? source.length).trim(),
  }));
  const multiple = /\b(?:tres|dos|varias|m[uú]ltiples)\s+opciones?\b|\bseleccione\s+las?\s+(?:tres|dos|varias)\b/i.test(mainCandidate);
  const parts = mainCandidate.split(/(?<=[?])\s+/);
  return { main: mainCandidate, situation: parts.slice(0, -1).join(" ").trim(),
    effectiveQuestion: parts.at(-1) || mainCandidate, options,
    optionsText: options.map((option) => `${option.label}. ${option.text}`).join("\n"),
    selectionMode: multiple ? "multiple" : "single_or_unspecified" };
}

function tokenize(text: string): string[] {
  const normalized = normalizeText(text);

  return Array.from(
    new Set(
      normalized
        .split(" ")
        .map((w) => w.trim())
        .filter(Boolean)
        .filter((w) => w.length >= 3)
        .filter((w) => !STOPWORDS.has(w))
    )
  );
}

function tokenLooksClose(queryToken: string, triggerToken: string): boolean {
  if (!queryToken || !triggerToken) return false;

  if (queryToken === triggerToken) return true;

  if (queryToken.length < 6 || triggerToken.length < 6) return false;

  if (Math.abs(queryToken.length - triggerToken.length) > 3) return false;

  return queryToken.startsWith(triggerToken) || triggerToken.startsWith(queryToken);
}

function triggerMatchesQuery(
  trigger: string,
  normalizedPregunta: string,
  preguntaTokens: string[]
): boolean {
  const normalizedTrigger = normalizeText(trigger);

  if (!normalizedTrigger) return false;

  const triggerTokens = tokenize(normalizedTrigger);

  if (!triggerTokens.length) return false;

  if (triggerTokens.length === 1) {
    const triggerToken = triggerTokens[0];

    return preguntaTokens.some((preguntaToken) =>
      tokenLooksClose(preguntaToken, triggerToken)
    );
  }

  if (normalizedPregunta.includes(normalizedTrigger)) {
    return true;
  }

  return triggerTokens.every((triggerToken) =>
    preguntaTokens.some((preguntaToken) =>
      tokenLooksClose(preguntaToken, triggerToken)
    )
  );
}

function getMatchedExpansions(
  pregunta: string,
  dominio: DominioBackend
): QueryExpansion[] {
  const normalizedPregunta = normalizeText(pregunta);
  const preguntaTokens = tokenize(normalizedPregunta);

  return QUERY_EXPANSIONS.filter((item) => {
    if (item.dominio && item.dominio !== dominio) return false;

    return item.triggers.some((trigger) =>
      triggerMatchesQuery(trigger, normalizedPregunta, preguntaTokens)
    );
  });
}


function isGremialRepresentationLicenseQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  const mentionsGremial =
    text.includes("gremial") ||
    text.includes("representacion gremial") ||
    text.includes("representación gremial") ||
    text.includes("delegado gremial") ||
    text.includes("delegados gremiales");

  if (!mentionsGremial) return false;

  const mentionsLicenseOrArticle =
    text.includes("licencia") ||
    text.includes("licencias") ||
    text.includes("franquicia") ||
    text.includes("franquicias") ||
    text.includes("articulo 40") ||
    text.includes("artículo 40") ||
    text.includes("art 40") ||
    text.includes("articulo 61") ||
    text.includes("artículo 61") ||
    text.includes("art 61") ||
    text.includes("representacion gremial") ||
    text.includes("representación gremial") ||
    text.includes("delegado gremial") ||
    text.includes("delegados gremiales");

  const asksForContactOrAdvice =
    text.includes("asesoramiento") ||
    text.includes("contacto") ||
    text.includes("whatsapp") ||
    text.includes("telefono") ||
    text.includes("teléfono") ||
    text.includes("numero") ||
    text.includes("número") ||
    text.includes("a que numero") ||
    text.includes("a qué número") ||
    text.includes("con quien") ||
    text.includes("con quién") ||
    text.includes("comunicarme");

  return mentionsLicenseOrArticle && !asksForContactOrAdvice;
}

function isGremialAdviceServiceQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  if (isGremialRepresentationLicenseQuestion(pregunta)) return false;

  const mentionsGremial =
    text.includes("asesoramiento gremial") ||
    text.includes("contacto gremial") ||
    text.includes("consulta gremial") ||
    text.includes("numero gremial") ||
    text.includes("número gremial") ||
    text.includes("area gremial") ||
    text.includes("área gremial") ||
    text.includes("gremial");

  if (!mentionsGremial) return false;

  const serviceIntent =
    text.includes("asesoramiento") ||
    text.includes("contacto") ||
    text.includes("whatsapp") ||
    text.includes("telefono") ||
    text.includes("teléfono") ||
    text.includes("numero") ||
    text.includes("número") ||
    text.includes("a que numero") ||
    text.includes("a qué número") ||
    text.includes("con quien") ||
    text.includes("con quién") ||
    text.includes("comunicarme") ||
    text.includes("sindicato") ||
    text.includes("sidca") ||
    text.includes("necesito");

  return serviceIntent;
}

function isAppNavigationServicesQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  const navigationIntent =
    text.includes("en que parte de la app") ||
    text.includes("en qué parte de la app") ||
    text.includes("en que parte") ||
    text.includes("en qué parte") ||
    text.includes("donde ingreso") ||
    text.includes("dónde ingreso") ||
    text.includes("donde debo ingresar") ||
    text.includes("dónde debo ingresar") ||
    text.includes("donde entrar") ||
    text.includes("dónde entrar") ||
    text.includes("donde buscar") ||
    text.includes("dónde buscar") ||
    text.includes("buscar en la app") ||
    text.includes("ingresar en la app") ||
    text.includes("entrar en la app") ||
    (text.includes("app") &&
      (text.includes("ingresar") ||
        text.includes("entrar") ||
        text.includes("buscar") ||
        text.includes("donde") ||
        text.includes("dónde") ||
        text.includes("parte") ||
        text.includes("seccion") ||
        text.includes("sección")));

  if (!navigationIntent) return false;

  return (
    text.includes("decreto") ||
    text.includes("decretos") ||
    text.includes("resolucion") ||
    text.includes("resolución") ||
    text.includes("ley") ||
    text.includes("leyes") ||
    text.includes("normativa") ||
    text.includes("legal") ||
    text.includes("titularizacion") ||
    text.includes("titularización") ||
    text.includes("titularizaci") ||
    text.includes("oficina") ||
    text.includes("tramite") ||
    text.includes("trámite") ||
    text.includes("tramites") ||
    text.includes("trámites") ||
    text.includes("documentacion") ||
    text.includes("documentación") ||
    text.includes("formulario") ||
    text.includes("formularios") ||
    text.includes("certificado") ||
    text.includes("certificados") ||
    text.includes("convenio") ||
    text.includes("convenios") ||
    text.includes("capacitacion") ||
    text.includes("capacitación") ||
    text.includes("curso") ||
    text.includes("cursos")
  );
}

function isMedicalCertificateQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  return /\b(?:certificados?\s+medicos?|carpetas?\s+medicas?)\b/.test(text);
}

function isApprovedCoursesServiceQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  if (parseNormativeReferences(pregunta).length || extractArticleNumbersFromQuery(pregunta).length) return false;
  if (/\b(?:licencias?|examen|rendir)\b/.test(text) || isMedicalCertificateQuestion(pregunta)) return false;

  const asksForInformation = /\b(?:donde|como|consult\w*|ver|veo|busc\w*|encuentr\w*|ubic\w*|acced\w*|obten\w*|estan|esta)\b/.test(text);
  const refersToApprovedCourses = /\b(?:cursos?\s+aprobados?|capacitaciones?\s+aprobadas?|(?:cursos?|capacitaciones?)\s+que\s+aprobe)\b/.test(text);
  return asksForInformation && refersToApprovedCourses;
}

function isTrainingCertificatesServiceQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  if (parseNormativeReferences(pregunta).length || extractArticleNumbersFromQuery(pregunta).length) return false;
  if (isMedicalCertificateQuestion(pregunta) || /\blicencias?\b/.test(text)) return false;
  return /\b(?:donde|como|consult\w*|ver|veo|busc\w*|encuentr\w*|ubic\w*|acced\w*|obten\w*|estan|esta)\b/.test(text)
    && /\bcertificados?\b/.test(text) && /\bcapacitaciones?\b/.test(text);
}

function classifyDomain(
  pregunta: string,
  dominio?: DominioBackend
): DominioBackend {
  const intentQuestion = parseQuestionStructure(pregunta).main;
  if (
    dominio === "licencias" ||
    dominio === "estatuto" ||
    dominio === "coberturas" ||
    dominio === "servicios" || (dominio !== undefined && ["nomenclador", "sumarios", "educacion_nacional", "educacion_provincial", "educacion_privada", "educacion_tecnico_profesional"].includes(dominio))
  ) {
    return dominio;
  }

  const text = normalizeText(intentQuestion);
  const hasExplicitNormReference = parseNormativeReferences(intentQuestion).length > 0;

  if (hasExplicitNormReference && cachedManifestSources.length) {
    const requestedNorms = parseNormativeReferences(intentQuestion);
    const sourceDomains = new Set<DominioBackend>();
    for (const requestedNorm of requestedNorms) {
      for (const source of cachedManifestSources.filter((candidate) => manifestSourceMatchesNorm(candidate, requestedNorm))) {
        const sourceId = String(source.id || "");
        const inferred = sourceId.includes("nomenclador") ? "nomenclador"
          : sourceId.startsWith("ley_26058") ? "educacion_tecnico_profesional"
          : sourceId.startsWith("ley_26206") ? "educacion_nacional"
          : sourceId.startsWith("ley_5381") ? "educacion_provincial"
          : sourceId.includes("educacion_privada") ? "educacion_privada"
          : sourceId.includes("sumarios") ? "sumarios"
          : isDominioBackend(source.dominio) ? source.dominio : undefined;
        if (inferred) sourceDomains.add(inferred);
      }
    }
    if (sourceDomains.size === 1) return Array.from(sourceDomains)[0];
    if (sourceDomains.size > 1) return "general";
  }

  if (/\b533\s*(?:\/\s*)?(?:21|2021)\b/.test(text)) return "coberturas";
  if (/\b636\s*(?:\/\s*)?2021\b/.test(text)) return "coberturas";
  if (/\b(?:2431\s*(?:\/\s*)?2016|2453\s*(?:\/\s*)?2019|1480\s*(?:\/\s*)?2019)\b/.test(text) || (!hasExplicitNormReference && text.includes("nomenclador"))) return "nomenclador";
  if (!hasExplicitNormReference && (text.includes("centro educativo") || text.includes("centros educativos") || text.includes("jardin maternal") || text.includes("jardines maternales") || text.includes("pasitos cuidados"))) return "nomenclador";
  if (/\b26\s*\.?\s*058\b/.test(text)) return "educacion_tecnico_profesional";
  if (/\b26\s*\.?\s*206\b/.test(text)) return "educacion_nacional";
  if (/\b5381\b/.test(text)) return "educacion_provincial";
  if (/\b3122\b/.test(text) || text.includes("estatuto")) return "estatuto";
  if (/\b3387\b/.test(text) || text.includes("educacion privada")) return "educacion_privada";
  if (hasExplicitNormReference) {
    const explicit = parseNormativeReferences(intentQuestion)[0];
    const normalizedNumber = explicit.number.replace(/\D/g, "");
    if (explicit.kind === "ley" && explicit.qualifier === "nacional") return "educacion_nacional";
    if (explicit.kind === "ley" && explicit.qualifier === "provincial") return "educacion_provincial";
    if (explicit.kind === "decreto-ley" && normalizedNumber === "3387") return "educacion_privada";
    if (explicit.kind === "decreto" && normalizedNumber === "1092") return "licencias";
    if (/\b(?:licencia|licencias|inasistencia|maternidad|tratamiento|franquicia)\b/.test(text)) return "licencias";
    return "general";
  }
  if (/\blicencias?\b/.test(text) && /\b(?:capacitacion|curso|examen|rendir)\b/.test(text)) return "licencias";
  if (isApprovedCoursesServiceQuestion(intentQuestion) || isTrainingCertificatesServiceQuestion(intentQuestion)) return "servicios";
  const nomenclatorMetrics = /\b(?:horas? (?:reloj|catedra)|minutos? reloj|carga horaria|punt(?:os?|aje)|incompatibilidad|jornada)\b/.test(text);
  const nomenclatorComparison = /\b(?:comparar|comparacion|compara|compar[aá]|diferencias?|versus|vs|contra)\b/.test(text);
  const teacherRoleAliases = ["director", "directora", "vicedirector", "vicedirectora", "secretario", "secretaria", "prosecretario", "prosecretaria", "maestro", "maestra", "profesor", "profesora", "preceptor", "preceptora", "bibliotecario", "bibliotecaria", "supervisor", "supervisora", "rector", "rectora", "vicerrector", "vicerrectora", "regente", "regenta", "bedel", "tutor", "tutora", "coordinador", "coordinadora", "ayudante", "maestro de sala", "maestro especial", "cargo docente"];
  const teachingRole = teacherRoleAliases.some((alias) => new RegExp(`(?:^|\\s)${alias.replace(/\s+/g, "\\s+")}(?:$|\\s)`).test(text));
  const coverageIntent = /\b(?:cobertura|asamblea|designaci[oó]n|vacante|suplencia|interinato|cabecera|lom|optar|tomar el cargo)\b/.test(text);
  const licenseIntent = /\b(?:licencia|licencias|rendir|examen|curso|capacitacion|tratamiento|asuntos? particulares|razones? particulares|familiar enfermo|fallecimiento|duelo|violencia|donacion|paternidad|nacimiento|progenitor varon)\b/.test(text);
  const normativeTrainingIntent = licenseIntent
    && /\b(?:auspicio oficial|regimen|articulo|docente|docentes)\b/.test(text)
    && /\b(?:capacitacion|congreso|perfeccionamiento|curso|simposio)\b/.test(text);
  if (normativeTrainingIntent) return "licencias";
  if ((nomenclatorMetrics || nomenclatorComparison) && teachingRole && !coverageIntent && !licenseIntent) return "nomenclador";

  if (isGremialAdviceServiceQuestion(pregunta) || isAppNavigationServicesQuestion(pregunta)) {
    return "servicios";
  }

  if (
    isClimateQuestion(pregunta) ||
    isUnjustifiedAbsenceQuestion(pregunta) ||
    isMaternityQuestion(pregunta) ||
    isSuperpositionQuestion(pregunta)
  ) {
    return "licencias";
  }

  if (isServicesQuestion(pregunta)) {
    return "servicios";
  }

  if (licenseIntent) return "licencias";

  if (text.includes("estatuto") || text.includes("ley 3122")) {
    return "estatuto";
  }

  if (
    text.includes("cobertura") ||
    text.includes("coberturas") ||
    text.includes("asamblea") ||
    text.includes("asambleas") ||
    text.includes("cabecera") ||
    text.includes("cabecera cero") ||
    text.includes("cabecera 0") ||
    text.includes("vacante") ||
    text.includes("vacantes") ||
    text.includes("lom") ||
    text.includes("fua") ||
    text.includes("formulario unico") ||
    text.includes("cargo desierto") ||
    text.includes("cargos desiertos") ||
    text.includes("horas catedra") ||
    text.includes("hora catedra") ||
    text.includes("interino") ||
    text.includes("interinos") ||
    text.includes("suplente") ||
    text.includes("suplentes")
  ) {
    return "coberturas";
  }

  if (
    text.includes("licencia") ||
    text.includes("licencias") ||
    text.includes("inasistencia") ||
    text.includes("justificacion") ||
    text.includes("razones particulares") ||
    text.includes("razones especiales") ||
    text.includes("franquicia") ||
    text.includes("maternidad") ||
    text.includes("enfermedad") ||
    text.includes("familiar") ||
    text.includes("examen") ||
    text.includes("capacitacion") ||
    text.includes("capacitaci") ||
    text.includes("capacitac") ||
    text.includes("perfeccionamiento") ||
    text.includes("perfeccion") ||
    text.includes("curso") ||
    text.includes("taller") ||
    text.includes("congreso")
  ) {
    return "licencias";
  }

  const rules: Record<DominioBackend, string[]> = {
    nomenclador: ["nomenclador", "centro educativo", "centros educativos", "jardin maternal", "jardines maternales"],
    sumarios: ["sumario", "sumarios", "procedimiento disciplinario", "instructor sumariante"],
    educacion_nacional: ["educacion nacional", "educación nacional", "ley nacional"],
    educacion_provincial: ["educacion provincial", "educación provincial", "estatuto docente provincial"],
    educacion_privada: ["educacion privada", "educación privada", "escuela privada"],
    educacion_tecnico_profesional: ["tecnico profesional", "técnico profesional", "educacion tecnica", "educación técnica"],
    licencias: [
      "licencia",
      "licencias",
      "inasistencia",
      "franquicia",
      "maternidad",
      "embarazo",
      "lactancia",
      "enfermedad",
      "tratamiento",
      "corto",
      "largo",
      "accidente",
      "familiar",
      "duelo",
      "matrimonio",
      "estudio",
      "estudios",
      "examen",
      "examenes",
      "rendir",
      "capacitacion",
      "capacitaci",
      "perfeccionamiento",
      "perfeccion",
      "violencia",
      "genero",
      "adopcion",
      "donacion",
      "sangre",
      "aislamiento",
      "climatica",
      "climaticas",
      "meteorologico",
      "fuerza mayor",
    ],
    estatuto: [
      "estatuto",
      "ley 3122",
      "ingreso",
      "docencia",
      "titular",
      "titularidad",
      "estabilidad",
      "traslado",
      "permuta",
      "ascenso",
      "junta",
      "clasificacion",
      "disciplina",
      "sancion",
      "sumario",
      "remuneracion",
      "deberes",
      "derechos",
    ],
    coberturas: [
      "cobertura",
      "coberturas",
      "asamblea",
      "asambleas",
      "cargo",
      "cargos",
      "horas",
      "catedra",
      "interino",
      "interinato",
      "suplente",
      "suplencia",
      "cabecera",
      "cabecera cero",
      "cabecera 0",
      "lom",
      "listado",
      "vacante",
      "vacantes",
      "fua",
      "opcion",
      "destino",
      "renuncia",
      "secundaria",
      "primaria",
      "inicial",
    ],
    servicios: [
      "servicio",
      "servicios",
      "contacto",
      "whatsapp",
      "telefono",
      "sede",
      "direccion",
      "turismo",
      "viajes",
      "reserva",
      "hoteleria",
      "hotel",
      "hoteles",
      "convenio",
      "convenios",
      "comercios",
      "casa del docente",
      "predio",
      "capacitaciones",
      "cursos disponibles",
      "aula virtual",
      "certificados",
      "entrega de certificados",
      "oficina de gestion",
      "oficina gesti",
      "oficina de gesti",
      "gestion expediente",
      "gesti expediente",
      "soporte tecnico",
      "afiliado adherente",
      "sidca radio",
      "sala de reuniones",
      "mi catamarca",
      "enlaces utiles",
      "simulador de sueldo",
    ],
    general: [
      "afiliacion",
      "afiliado",
      "afiliados",
      "oficina",
      "horario",
      "contacto",
      "telefono",
      "whatsapp",
      "certificado",
      "formulario",
      "beneficio",
      "tramite",
      "sindicato",
      "gestion",
    ],
  };

  let bestDomain: DominioBackend = "general";
  let bestScore = 0;

  for (const domain of Object.keys(rules) as DominioBackend[]) {
    const score = rules[domain].reduce((acc, keyword) => {
      return text.includes(normalizeText(keyword)) ? acc + 1 : acc;
    }, 0);

    if (score > bestScore) {
      bestScore = score;
      bestDomain = domain;
    }
  }

  return bestDomain;
}

function isDominioBackend(value: unknown): value is DominioBackend {
  return ["licencias", "estatuto", "general", "coberturas", "servicios", "nomenclador", "sumarios", "educacion_nacional", "educacion_provincial", "educacion_privada", "educacion_tecnico_profesional"].includes(String(value));
}

function getFilenameFromUrl(url: string, fallback: string): string {
  try {
    const parsed = new URL(url);
    const parts = parsed.pathname.split("/").filter(Boolean);
    return parts[parts.length - 1] || fallback;
  } catch {
    return fallback;
  }
}

function getFallbackSourceConfigs(): SourceConfig[] {
  const licenciasUrl =
    getEnv("SIDCA_DOCS_LICENCIAS_URL") || DEFAULT_LICENCIAS_URL;

  const estatutoUrl =
    getEnv("SIDCA_DOCS_ESTATUTO_URL") || DEFAULT_ESTATUTO_URL;

  const generalUrl = getEnv("SIDCA_DOCS_GENERAL_URL") || DEFAULT_GENERAL_URL;

  const coberturasUrl =
    getEnv("SIDCA_DOCS_COBERTURAS_URL") || DEFAULT_COBERTURAS_URL;

  const serviciosUrl =
    getEnv("SIDCA_DOCS_SERVICIOS_URL") || DEFAULT_SERVICIOS_URL;

  const sources: SourceConfig[] = [
    {
      dominio: "licencias",
      source: licenciasUrl,
      filename: "regimen_licencias_docentes.json",
      referencia: "Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes",
    },
    {
      dominio: "estatuto",
      source: estatutoUrl,
      filename: "texto_provincial_para_firestore.json",
      referencia: "Ley Nº 3122 – Estatuto del Docente Provincial",
    },
    {
      dominio: "general",
      source: generalUrl,
      filename: "consultas_generales.json",
      referencia: "Consultas generales SiDCa",
    },
    {
      dominio: "coberturas",
      source: coberturasUrl,
      filename: "decreto_636_coberturas_docentes.json",
      referencia:
        "Dcto. Acdo. Nº 636/2021 – Sistema de Asamblea Pública de Coberturas",
    },
    {
      dominio: "servicios",
      source: serviciosUrl,
      filename: "servicios_sidca_app.json",
      referencia: "Información institucional disponible en la App SiDCa",
    },
  ];

  return sources.filter((source) => Boolean(source.source));
}

async function getSourceConfigs(): Promise<SourceConfig[]> {
  const manifestUrl =
    getEnv("SIDCA_DOCS_MANIFEST_URL") || DEFAULT_MANIFEST_URL;

  if (manifestUrl) {
    try {
      const manifest = (await loadJsonFromSource(manifestUrl)) as SourcesManifest;
      cachedManifestSources = Array.isArray(manifest.fuentes) ? manifest.fuentes : [];
      cachedInactiveSourceLabels = (manifest.fuentes || []).filter((fuente) => fuente.activo === false)
        .map((fuente) => [fuente.id, fuente.nombre, fuente.referencia].filter(Boolean).join(" "));

      const inferDomainFromSourceId = (sourceId: string): DominioBackend | undefined => {
        if (sourceId.includes("nomenclador")) return "nomenclador";
        if (sourceId.startsWith("ley_26058")) return "educacion_tecnico_profesional";
        if (sourceId.startsWith("ley_26206")) return "educacion_nacional";
        if (sourceId.startsWith("ley_5381")) return "educacion_provincial";
        if (sourceId.includes("educacion_privada")) return "educacion_privada";
        if (sourceId.includes("sumarios")) return "sumarios";
        if (sourceId.includes("licencias")) return "licencias";
        if (sourceId.includes("estatuto")) return "estatuto";
        if (sourceId.includes("consultas_generales")) return "general";
        if (sourceId.includes("coberturas") || sourceId.includes("movilidad")) return "coberturas";
        if (sourceId.includes("servicios")) return "servicios";
        return undefined;
      };

      const manifestSources = (manifest.fuentes || [])
        .filter((fuente) => fuente.activo === true)
        .filter((fuente) => fuente.url && (isDominioBackend(fuente.dominio) || inferDomainFromSourceId(String(fuente.id || ""))))
        .map((fuente) => {
          const source = String(fuente.url);
          const sourceId = String(fuente.id || "");
          const dominio = (sourceId.includes("nomenclador") ? "nomenclador"
            : sourceId.startsWith("ley_26058") ? "educacion_tecnico_profesional"
            : sourceId.startsWith("ley_26206") ? "educacion_nacional"
            : sourceId.startsWith("ley_5381") ? "educacion_provincial"
            : sourceId.includes("educacion_privada") ? "educacion_privada"
            : sourceId.includes("sumarios") ? "sumarios"
            : (isDominioBackend(fuente.dominio) ? fuente.dominio : inferDomainFromSourceId(sourceId))) as DominioBackend;

          return {
            id: fuente.id,
            dominio,
            source,
            filename: getFilenameFromUrl(source, `${fuente.id || dominio}.json`),
            referencia:
              fuente.referencia ||
              fuente.nombre ||
              fuente.id ||
              getFilenameFromUrl(source, `${dominio}.json`),
          };
        });

      if (manifestSources.length > 0) {
        cachedSourceConfigs = manifestSources;
        console.log(
          `[groqWorkflow] Fuentes cargadas desde índice: ${manifestSources.length}`
        );

        return manifestSources;
      }

      console.warn("[groqWorkflow] manifest_has_no_active_sources");
      cachedSourceConfigs = [];
      return [];
    } catch (error: any) {
      console.warn(
        "[groqWorkflow] manifest_load_failed",
        { code: "manifest_load_failed" },
      );
    }
  }

  if (cachedSourceConfigs) {
    console.warn("[groqWorkflow] manifest_stale_configuration_used");
    return cachedSourceConfigs;
  }
  throw new Error("document_manifest_unavailable");
}

async function loadJsonFromSource(source: string): Promise<unknown> {
  if (workflowTestDependencies.fetchJson) return workflowTestDependencies.fetchJson(source);
  if (/^https?:\/\//i.test(source)) {
    const controller = new AbortController();
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 15000);

    try {
      const response = await fetch(source, {
        signal: controller.signal,
        headers: {
          accept: "application/json,text/plain,*/*",
        },
      });

      if (!response.ok) {
        throw new Error(
          `No se pudo cargar ${source}. Estado HTTP ${response.status}`
        );
      }

      const text = await response.text();
      return JSON.parse(text.replace(/^\uFEFF/, ""));
    } finally {
      globalThis.clearTimeout(timeoutId);
    }
  }

  const text = await readFile(source, "utf-8");
  return JSON.parse(text.replace(/^\uFEFF/, ""));
}

function primitiveToText(value: unknown): string {
  if (value === null || value === undefined) return "";

  if (typeof value === "string") return value;

  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }

  return "";
}

function objectToText(value: unknown, depth = 0): string {
  if (depth > 6) return "";

  const primitive = primitiveToText(value);
  if (primitive) return primitive;

  if (Array.isArray(value)) {
    return value
      .map((item) => objectToText(item, depth + 1))
      .filter(Boolean)
      .join("\n");
  }

  if (typeof value === "object" && value !== null) {
    return Object.entries(value as Record<string, unknown>)
      .filter(([key]) => {
        const normalizedKey = normalizeText(key);

        return ![
          "embedding",
          "vector",
          "idvector",
          "createdat",
          "updatedat",
        ].includes(normalizedKey);
      })
      .map(([key, item]) => {
        const text = objectToText(item, depth + 1);
        if (!text) return "";

        const normalizedKey = normalizeText(key);

        if (
          [
            "contenido",
            "texto",
            "respuesta",
            "descripcion",
            "titulo",
            "titulo_articulo",
            "pregunta",
            "articulo",
            "fuente",
            "keywords",
            "otorgante",
            "interviniente",
            "seccion",
            "nivel",
            "tipo",
            "categoria",
            "contenido",
            "respuesta_sugerida",
            "ubicacion_app",
            "preguntas_relacionadas",
            "palabras_clave",
            "whatsapp",
            "url",
            "direccion",
            "aula_virtual",
          ].includes(normalizedKey)
        ) {
          return text;
        }

        return `${key}: ${text}`;
      })
      .filter(Boolean)
      .join("\n");
  }

  return "";
}

function getObjectField(item: unknown, keys: string[]): string | undefined {
  if (typeof item !== "object" || item === null) return undefined;

  const obj = item as Record<string, unknown>;

  for (const key of keys) {
    const value = obj[key];

    if (value !== null && value !== undefined) {
      const text = primitiveToText(value).trim();
      if (text) return text;
    }
  }

  return undefined;
}

function getAsesoramientoGremialContact(
  chunks: LocalChunk[]
): BackendServiceContact | undefined {
  const chunk = chunks.find((item) => {
    if (item.dominio !== "servicios") return false;

    const id = getServiceItemId(item);
    if (id === "sidca_asesoramiento_gremial") return true;

    const title =
      item.titulo ||
      item.descripcion ||
      getObjectField(item.raw, ["categoria", "titulo", "nombre"]) ||
      "";
    return normalizeText(title).includes("asesoramiento gremial");
  });

  if (!chunk || typeof chunk.raw !== "object" || chunk.raw === null) {
    return undefined;
  }

  const raw = chunk.raw as Record<string, unknown>;
  let contact: Record<string, unknown> | undefined;

  const rawContact = raw.contact ?? raw.contacto;

  if (typeof rawContact === "object" && rawContact !== null) {
    contact = rawContact as Record<string, unknown>;
  } else if (Array.isArray(raw.contactos)) {
    const match = raw.contactos.find((item) => {
      if (typeof item !== "object" || item === null) return false;
      const area = getObjectField(item, ["area", "nombre"]) || "";
      return normalizeText(area).includes("asesoramiento");
    });
    if (typeof match === "object" && match !== null) {
      contact = match as Record<string, unknown>;
    }
  }

  const whatsapp = getObjectField(contact, ["whatsapp", "telefono", "celular"]);
  const url = getObjectField(contact, ["url"]);
  const area =
    getObjectField(contact, ["area", "nombre"]) || "Asesoramiento Gremial";

  if (!whatsapp && !url) return undefined;

  return { area, whatsapp, url };
}

function extractArticleRefs(value?: string): string[] {
  if (!value) return [];

  const matches = normalizeText(value).match(/\d+/g) || [];

  return Array.from(new Set(matches));
}

function extractArticle(text: string, item: unknown): string | undefined {
  const direct = getObjectField(item, ["articulo", "artículo", "article"]);

  if (direct) return direct;

  const match = text.match(/art(?:i|í)culo\s+(\d+)/i);
  if (match?.[1]) return match[1];

  const bracketMatch = text.match(/\[art(?:i|í)culo\s+(\d+)/i);
  if (bracketMatch?.[1]) return bracketMatch[1];

  return undefined;
}

function extractTitle(item: unknown): string | undefined {
  return getObjectField(item, [
    "titulo_articulo",
    "título_articulo",
    "titulo",
    "título",
    "descripcion",
    "descripción",
    "pregunta",
    "tema",
    "nombre",
  ]);
}

function isResumenContainer(item: unknown): boolean {
  if (typeof item !== "object" || item === null) return false;

  const titulo = normalizeText(getObjectField(item, ["titulo", "título"]) || "");
  const tipo = normalizeText(getObjectField(item, ["tipo"]) || "");
  const contenido = (item as Record<string, unknown>).contenido;

  return (
    Array.isArray(contenido) &&
    (titulo.includes("resumen") || tipo.includes("tabla"))
  );
}

function cleanArticleTextByArticle(
  articulo: string | undefined,
  text: string
): string {
  let clean = text;
  const article = String(articulo || "").trim();

  if (article === "35") {
    clean = clean.replace(/________________________________________[\s\S]*$/i, "").trim();
  }

  if (article === "36") {
    clean = clean
      .replace(/________________________________________\s*PARA REALIZAR ESTUDIOS[\s\S]*$/i, "")
      .trim();
  }

  if (article === "41") {
    clean = clean
      .replace(/LICENCIAS EXTRAORDINARIAS SIN GOCE DE HABERES[\s\S]*$/i, "")
      .trim();
  }

  if (article === "49") {
    clean = clean
      .replace(/________________________________________\s*CAPITULO VI\s*-\s*JUSTIFICACI[ÓO]N DE INASISTENCIAS[\s\S]*$/i, "")
      .trim();
  }

  if (article === "52") {
    clean = clean
      .replace(/________________________________________\s*SUPERPOSICI[ÓO]N DE HORARIOS[\s\S]*$/i, "")
      .trim();
  }

  if (article === "60") {
    clean = clean
      .replace(/________________________________________\s*DELEGADOS GREMIALES[\s\S]*$/i, "")
      .trim();
  }

  return clean;
}

function makeArticleChunk(
  item: unknown,
  source: SourceConfig,
  index: number,
  prefix = ""
): LocalChunk | null {
  const rawText = objectToText(item).trim();

  if (!rawText) return null;

  const titulo = extractTitle(item);
  const articulo = extractArticle(rawText, item);
  const text = cleanArticleTextByArticle(articulo, rawText);
  const articleRefs = extractArticleRefs(articulo);

  return {
    id: `${source.dominio}-${source.filename}-${index}-${articulo || "sin-articulo"}`,
    sourceId: source.id,
    kind: articulo ? "articulo" : "documento",
    dominio: source.dominio,
    filename: source.filename,
    source: source.source,
    referencia: source.referencia,
    articulo,
    articleRefs,
    titulo: prefix && titulo ? `${prefix} - ${titulo}` : titulo || prefix || undefined,
    descripcion: getObjectField(item, ["descripcion", "descripción"]),
    otorgante: getObjectField(item, ["otorgante"]),
    interviniente: getObjectField(item, ["interviniente"]),
    seccion: getObjectField(item, ["seccion", "sección"]),
    nivel: getObjectField(item, ["nivel"]),
    tipo: getObjectField(item, ["tipo"]),
    norma: getObjectField(item, ["norma", "numero_norma", "número_norma", "documento", "ley", "decreto", "resolucion", "resolución"]) || source.referencia,
    metadata: typeof item === "object" && item !== null ? item as Record<string, unknown> : undefined,
    text,
    raw: item,
  };
}

function makeResumenChunk(
  row: unknown,
  source: SourceConfig,
  index: number,
  prefix = "Resumen de Licencia"
): LocalChunk | null {
  if (typeof row !== "object" || row === null) return null;

  const articulo = getObjectField(row, ["articulo", "artículo"]);
  const descripcion = getObjectField(row, ["descripcion", "descripción"]);
  const otorgante = getObjectField(row, ["otorgante"]);
  const interviniente = getObjectField(row, ["interviniente"]);
  const seccion = getObjectField(row, ["seccion", "sección"]);
  const nivel = getObjectField(row, ["nivel"]);
  const tipo = getObjectField(row, ["tipo"]);

  const text = [
    prefix,
    articulo ? `Artículo/s: ${articulo}` : "",
    descripcion ? `Descripción: ${descripcion}` : "",
    seccion ? `Sección: ${seccion}` : "",
    nivel ? `Nivel: ${nivel}` : "",
    tipo ? `Tipo: ${tipo}` : "",
    otorgante ? `Funcionario otorgante: ${otorgante}` : "",
    interviniente ? `Funcionario interviniente: ${interviniente}` : "",
  ]
    .filter(Boolean)
    .join("\n");

  if (!text.trim()) return null;

  return {
    id: `${source.dominio}-${source.filename}-resumen-${index}-${articulo || "sin-articulo"}`,
    kind: "resumen",
    dominio: source.dominio,
    filename: source.filename,
    source: source.source,
    referencia: source.referencia,
    articulo,
    articleRefs: extractArticleRefs(articulo),
    titulo: prefix,
    descripcion,
    otorgante,
    interviniente,
    seccion,
    nivel,
    tipo,
    text,
    raw: row,
  };
}

function extractChunksFromJson(data: unknown, source: SourceConfig): LocalChunk[] {
  if (typeof data === "object" && data !== null && !Array.isArray(data)) {
    const envelope = data as Record<string, unknown>;
    const nested = Array.isArray(envelope.registros)
      ? envelope.registros
      : Array.isArray(envelope.servicios)
      ? envelope.servicios
      : null;
    if (nested) {
      const derivedDomain: DominioBackend = source.id?.includes("nomenclador")
        ? "nomenclador"
        : source.id?.startsWith("ley_26058") ? "educacion_tecnico_profesional"
        : source.id?.startsWith("ley_26206") ? "educacion_nacional"
        : source.id?.startsWith("ley_5381") ? "educacion_provincial"
        : source.id?.includes("educacion_privada") ? "educacion_privada"
        : source.id?.includes("sumarios") ? "sumarios"
        : source.dominio;
      const derivedSource = { ...source, dominio: derivedDomain, referencia: String(envelope.fuente && typeof envelope.fuente === "object" ? (envelope.fuente as any).norma || source.referencia : source.referencia) };
      const chunks = nested.map((item, index) => makeArticleChunk(item, derivedSource, index)).filter((chunk): chunk is LocalChunk => Boolean(chunk));
      const metadata = ["estado_vigencia", "actualizacion", "instruccion_chatbot", "instrucciones_chatbot", "observaciones", "notas", "tipo", "control_documental", "articulos_faltantes", "articulos_repetidos", "url_texto_actualizado"]
        .map((key) => `${key}: ${objectToText(envelope[key])}`).filter((value) => !value.endsWith(": ")).join("\n");
      if (metadata) for (const chunk of chunks) chunk.metadata = { ...chunk.metadata, ...(envelope as Record<string, unknown>) };
      return chunks;
    }
  }
  if (Array.isArray(data)) {
    const chunks: LocalChunk[] = [];
    const controls = data.filter((item: any) => item && typeof item === "object" && normalizeText(String(item.tipo || "")) === "control documental");
    const normativaRows = data.filter((item: any) => !(item && typeof item === "object" && normalizeText(String(item.tipo || "")) === "control documental"));

    normativaRows.forEach((originalItem: any, index) => {
      const matchingControl = controls.find((control: any) => {
        const controlDocument = normalizeText(String(control.documento || ""));
        const rowDocument = normalizeText(String(originalItem?.documento || originalItem?.documento_normativo || ""));
        return controlDocument && rowDocument && (controlDocument === rowDocument || rowDocument.includes(controlDocument));
      });
      const item = matchingControl ? { ...originalItem, control_documental: matchingControl } : originalItem;
      if (isResumenContainer(item)) {
        const obj = item as Record<string, unknown>;
        const titulo =
          getObjectField(item, ["titulo", "título"]) || "Resumen de Licencia";
        const contenido = obj.contenido;

        if (Array.isArray(contenido)) {
          contenido.forEach((row, rowIndex) => {
            const chunk = makeResumenChunk(row, source, rowIndex, titulo);
            if (chunk) chunks.push(chunk);
          });
        }

        return;
      }

      const chunk = makeArticleChunk(item, source, index);
      if (chunk) chunks.push(chunk);
    });

    return chunks;
  }

  if (typeof data === "object" && data !== null) {
    if (isResumenContainer(data)) {
      const obj = data as Record<string, unknown>;
      const titulo =
        getObjectField(data, ["titulo", "título"]) || "Resumen de Licencia";
      const contenido = obj.contenido;

      if (Array.isArray(contenido)) {
        return contenido
          .map((row, index) => makeResumenChunk(row, source, index, titulo))
          .filter((chunk): chunk is LocalChunk => Boolean(chunk));
      }
    }

    const obj = data as Record<string, unknown>;
    const chunks: LocalChunk[] = [];

    for (const [key, value] of Object.entries(obj)) {
      if (Array.isArray(value)) {
        value.forEach((item, index) => {
          if (isResumenContainer(item)) {
            const inner = item as Record<string, unknown>;
            const titulo =
              getObjectField(item, ["titulo", "título"]) ||
              key ||
              "Resumen de Licencia";

            if (Array.isArray(inner.contenido)) {
              inner.contenido.forEach((row, rowIndex) => {
                const chunk = makeResumenChunk(row, source, rowIndex, titulo);
                if (chunk) chunks.push(chunk);
              });
            }

            return;
          }

          const chunk = makeArticleChunk(item, source, chunks.length + index, key);
          if (chunk) chunks.push(chunk);
        });
      }
    }

    if (chunks.length) return chunks;

    const singleChunk = makeArticleChunk(data, source, 0);
    return singleChunk ? [singleChunk] : [];
  }

  const singleChunk = makeArticleChunk(data, source, 0);
  return singleChunk ? [singleChunk] : [];
}

async function mapConcurrenciaLimitada<T, R>(
  items: T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIndex = 0;

  const runWorker = async () => {
    while (true) {
      const index = nextIndex++;
      if (index >= items.length) return;
      results[index] = await worker(items[index], index);
    }
  };

  await Promise.all(
    Array.from(
      { length: Math.min(Math.max(concurrency, 1), items.length || 1) },
      () => runWorker(),
    ),
  );

  return results;
}

async function loadLocalChunks(): Promise<LocalChunk[]> {
  const ttl = Number(getEnv("LOCAL_RAG_CACHE_TTL_MS") || 5 * 60 * 1000);
  const now = workflowNow();

  if (cachedChunks && now - cachedAt < ttl) {
    console.log("[groqWorkflow] documents_cache_hit", {
      fragmentos: cachedChunks.length,
    });
    return cachedChunks;
  }

  if (loadingChunksPromise) {
    console.log("[groqWorkflow] documents_load_shared");
    return loadingChunksPromise;
  }

  loadingChunksPromise = (async () => {
    const startedAt = Date.now();
    const sources = await getSourceConfigs();
    console.log("[groqWorkflow] documents_load_start", {
      fuentes: sources.length,
    });

    const resultados = await mapConcurrenciaLimitada(
      sources,
      SOURCE_LOAD_CONCURRENCY,
      async (source) => {
        try {
          const json = await loadJsonFromSource(source.source);
          return { ok: true, chunks: extractChunksFromJson(json, source) };
        } catch {
          console.warn(
            `[groqWorkflow] source_load_failed ${source.filename}`,
            { code: "source_load_failed" },
          );
          return { ok: false, chunks: [] as LocalChunk[] };
        }
      },
    );

    cachedSourceLoadStatus = new Map(sources.map((source, index) => [source.id || source.source, resultados[index]?.ok === true]));

    const chunks = resultados.flatMap((resultado) => resultado.chunks);
    const cargaCompleta = resultados.length === sources.length &&
      resultados.every((resultado) => resultado.ok);

    if (cargaCompleta && chunks.length > 0) {
      const nextVersion = createHash("sha256").update(JSON.stringify({ sources, chunks })).digest("hex");
      const corpusChanged = cachedChunksVersion !== nextVersion;
      cachedChunks = chunks;
      cachedChunksComplete = chunks;
      cachedAt = workflowNow();
      cachedChunksVersion = nextVersion;
      if (corpusChanged) responseCache.clear();
    } else if (cachedChunksComplete) {
      const activeSourceUrls = new Set(sources.map((source) => source.source));
      const safeStaleChunks = cachedChunksComplete.filter((chunk) => activeSourceUrls.has(chunk.source));
      const nextVersion = createHash("sha256").update(JSON.stringify({ sources, chunks: safeStaleChunks })).digest("hex");
      const corpusChanged = cachedChunksVersion !== nextVersion;
      cachedChunks = safeStaleChunks;
      cachedChunksVersion = nextVersion;
      if (corpusChanged) responseCache.clear();
      console.warn("[groqWorkflow] documents_stale_cache_used", {
        fuentesFallidas: resultados.filter((resultado) => !resultado.ok).length,
        fragmentos: safeStaleChunks.length,
      });
      if (!safeStaleChunks.length) throw new Error("no_safe_documents_after_partial_failure");
      return safeStaleChunks;
    } else {
      throw new Error("initial_documents_unavailable");
    }

    console.log("[groqWorkflow] documents_loaded", {
      fuentes: sources.length,
      fragmentos: chunks.length,
      cargaCompleta,
      duracionMs: Date.now() - startedAt,
    });

    return chunks;
  })();

  try {
    return await loadingChunksPromise;
  } finally {
    loadingChunksPromise = null;
  }
}

function manifestSourceMatchesNorm(source: ManifestFuente, requested: ReturnType<typeof parseNormativeReferences>[number]): boolean {
  const sourceIdentity = [source.id, source.nombre, source.referencia, source.url]
    .filter(Boolean).join(" ")
    .replace(/decreto[_ ]ley/gi, "decreto-ley")
    .replace(/(decreto(?:\s+acuerdo)?|ley|resoluci[oó]n)[-_ ](\d{2,5})[-_ ](\d{4})\b/gi, "$1 $2/$3")
    .replace(/_/g, " ");
  return chunkMatchesNormativeReference({ sourceId: sourceIdentity, source: sourceIdentity, norm: sourceIdentity,
    jurisdiction: String((source as any).jurisdiccion || ""), metadata: source as Record<string, unknown>, text: sourceIdentity }, requested);
}

function explicitNormativeCorpusLimitation(question: string, chunks: LocalChunk[]): string | null {
  const norms = Array.from(new Map(parseNormativeReferences(question).map((norm) => [
    [norm.kind, norm.number, norm.year || "", norm.qualifier || "", norm.jurisdiction || ""].join("|"), norm,
  ])).values());
  if (!norms.length) return null;
  const requestedArticles = extractArticleNumbersFromQuery(question);
  const articleAssociations = extractNormArticleAssociations(question);
  const limits: string[] = [];
  for (const norm of norms) {
    const matchingManifestSources = cachedManifestSources.filter((source) => manifestSourceMatchesNorm(source, norm));
    const label = `${norm.kind === "decreto-ley" ? "Decreto-Ley" : norm.kind === "decreto" ? "Decreto" : norm.kind === "ley" ? "Ley" : "Resolución"}${norm.qualifier === "acuerdo" ? " Acuerdo" : norm.qualifier ? ` ${norm.qualifier}` : ""} ${norm.number}${norm.year ? `/${norm.year}` : ""}`;
    if (!matchingManifestSources.length) {
      limits.push(`${label}: no está incorporada al manifiesto documental activo; no se sustituirá por una norma de temática similar.`);
      continue;
    }
    const activeSources = matchingManifestSources.filter((source) => source.activo === true && source.url);
    if (!activeSources.length) {
      limits.push(`${label}: la fuente está inactiva en el manifiesto y no se utiliza para responder.`);
      continue;
    }
    const sourceKey = (source: ManifestFuente) => String(source.id || source.url || "");
    const matchingLoadedChunks = chunks.filter((chunk) => chunkMatchesNormativeReference({
      sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
      jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
    }, norm));
    const sourceIdsInChunks = new Set(matchingLoadedChunks.map((chunk) => String(chunk.sourceId || "")));
    const hasUnavailableSource = activeSources.some((source) => cachedSourceLoadStatus.get(sourceKey(source)) === false
      || cachedSourceLoadStatus.get(sourceKey(source)) === undefined);
    if (!matchingLoadedChunks.length || !activeSources.some((source) => sourceIdsInChunks.has(String(source.id || "")))) {
      if (hasUnavailableSource) limits.push(`${label}: la fuente está activa, pero no pudo descargarse temporalmente. Probá nuevamente más tarde.`);
      else limits.push(`${label}: la fuente activa se descargó, pero no produjo fragmentos normativos identificables; no hay respaldo disponible para responder.`);
      continue;
    }
    if (requestedArticles.length) {
      const associatedArticles = Array.from(new Set(articleAssociations.filter((pair) => normativeIdentityKey(pair.norm) === normativeIdentityKey(norm)).map((pair) => pair.article)));
      const articlesForThisNorm = associatedArticles.length ? associatedArticles : isNormReferencedAsModifier(question, norm) ? [] : requestedArticles;
      const missing = articlesForThisNorm.filter((article) => !matchingLoadedChunks.some((chunk) => chunk.kind === "articulo" && chunkMatchesNormativeArticle(chunk, norm, article)));
      if (missing.length) limits.push(`${label}: la fuente está disponible, pero no contiene el/los artículo/s solicitado/s: ${missing.join(", ")}.`);
    }
  }
  return limits.length ? `No puedo confirmar la respuesta normativa solicitada. ${limits.join(" ")}` : null;
}

function expandQuestion(pregunta: string, dominio: DominioBackend): string {
  const expansions = getMatchedExpansions(pregunta, dominio);
  const expandedTerms = expansions.flatMap((item) => item.terms).join(" ");

  const domainBase =
    dominio === "licencias"
      ? "licencia justificacion franquicia docente regimen articulo"
      : dominio === "estatuto"
      ? "estatuto docente ley 3122 derechos deberes carrera docente articulo"
      : dominio === "coberturas"
      ? "asamblea publica cobertura cargos horas catedra interinato suplencia cabecera cero lom fua decreto 636"
      : dominio === "servicios"
      ? "servicios app sidca contacto whatsapp beneficios turismo viajes casa del docente convenios capacitaciones certificados oficina gestion asesoramiento"
      : "consulta general sindicato afiliado tramite formulario beneficio";

  return `${pregunta} ${domainBase} ${expandedTerms}`.trim();
}

function extractArticleNumbersFromQuery(pregunta: string): string[] {
  const normalized = normalizeText(pregunta);
  const results = new Set<string>();
  const originalReferences = /\b(?:art(?:í|i)culos?|arts?)\.?\s*(\d+(?:\s*(?:,|y|e)\s*\d+)*)/gi;
  let originalMatch: RegExpExecArray | null;
  while ((originalMatch = originalReferences.exec(pregunta)) !== null) {
    for (const number of originalMatch[1].match(/\d+/g) || []) results.add(number);
  }
  const references = /\b(?:articulos?|arts?)\.?\s*(\d+(?:\s*(?:,|y|e)\s*\d+)*)/g;
  let match: RegExpExecArray | null;
  while ((match = references.exec(normalized)) !== null) {
    for (const number of match[1].match(/\d+/g) || []) results.add(number);
  }

  return Array.from(results);
}

function isComplexNormativeQuery(question: string, parsed?: ParsedQuestion): boolean {
  const text = normalizeText(question);
  return Boolean(parsed?.options.length)
    || extractArticleNumbersFromQuery(question).length !== 1
    || /\b(?:explica|explicar|explicame|recupera|recuperar|alternativas?|compara|comparar|comparacion|comparando|diferencias?|contrasta|contrastar|contraste|versus|vs|calcula|calcular|cuantos?|cuantas?|autoridad|funcionario|otorgante|interviniente|responsable|incisos?|apartados?)\b/.test(text)
    || /\b(?:en mi caso|para mi situacion|situacion concreta|caso particular|me corresponde|puedo solicitar|debo presentar|como se aplica|aplicacion al caso|interpretacion|que significa|que requisitos|requisitos aplicables|si ya|utilic\w*|reincorpor\w*|hace\s+\d+|una vez|despues de|agot\w*)\b/.test(text);
}

function isDirectNormativeTextRequest(question: string, parsed?: ParsedQuestion): boolean {
  if (isComplexNormativeQuery(question, parsed)) return false;
  const text = normalizeText(question);
  const textualVerb = /\b(?:transcrib(?:e|i|ime|ir|irme|irlo|irla)|transcripcion|copi(?:a|ame|ar|arme)|texto\s+(?:literal|completo)|que\s+(?:dice|establece|dispone)|mostrame|dame\s+(?:el\s+)?(?:texto|contenido)|dame\s+(?:el\s+)?articulo)\b/.test(text);
  return textualVerb && extractArticleNumbersFromQuery(question).length === 1;
}

function isNormativeInterpretationRequest(question: string): boolean {
  const text = normalizeText(question);
  return /\b(?:explica|explicar|explicame|recupera|recuperar|interpreta|interpretar|interpretacion|significa|implica|aplica|aplicacion|efecto|alcance|alternativas?|me corresponde|puedo|debo|en mi caso|si soy|si tengo|si ya|utilic\w*|reincorpor\w*|hace\s+\d+|una vez|despues de|agot\w*|cuando se|requisitos|condiciones|calcula|cuantos?|cuantas?)\b/.test(text)
    && !isDirectNormativeTextRequest(question);
}

type NormArticleAssociation = { norm: ReturnType<typeof parseNormativeReferences>[number]; article: string };

function normativeIdentityKey(norm: ReturnType<typeof parseNormativeReferences>[number]): string {
  return [norm.kind, norm.number, norm.year || "", norm.qualifier || "", norm.jurisdiction || ""].join("|");
}

type RequestedNormativeTarget = { norm: ReturnType<typeof parseNormativeReferences>[number]; article: string; chunk: LocalChunk };
type RequestedNormativeResolution = { targets: RequestedNormativeTarget[]; clarification?: string };

function resolveRequestedNormativeTargets(question: string, chunks: LocalChunk[]): RequestedNormativeResolution | null {
  const requestedNorms = Array.from(new Map(parseNormativeReferences(question).map((norm) => [normativeIdentityKey(norm), norm])).values());
  const associations = extractNormArticleAssociations(question)
    .filter(({ norm }) => requestedNorms.some((requested) => normativeIdentityKey(requested) === normativeIdentityKey(norm)));
  if (!requestedNorms.length || !associations.length) return null;
  const uniqueAssociations = Array.from(new Map(associations.map((pair) => [
    `${normativeIdentityKey(pair.norm)}|${pair.article}`, pair,
  ])).values());
  const targets: RequestedNormativeTarget[] = [];
  for (const pair of uniqueAssociations) {
    const modifierRequested = isNormReferencedAsModifier(question, pair.norm);
    const candidates = chunks.filter((chunk) => chunk.kind === "articulo"
      && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article)
      && (modifierRequested ? localChunkNormativeRole(chunk, pair.norm) === "modifier"
        : ["original", "unspecified"].includes(String(localChunkNormativeRole(chunk, pair.norm)))));
    if (!candidates.length) {
      return { targets: [], clarification: `No encontré el artículo ${pair.article} de la norma solicitada en las fuentes documentales activas. No lo completaré con otra norma ni presentaré una comparación como completa.` };
    }
    const identities = new Map<string, LocalChunk[]>();
    for (const candidate of candidates) {
      const identity = primaryNormativeIdentity(candidate);
      const key = identity ? normativeIdentityKey(identity) : `${candidate.sourceId || candidate.filename}|${candidate.referencia}`;
      identities.set(key, [...(identities.get(key) || []), candidate]);
    }
    if (identities.size > 1) {
      const alternatives = Array.from(identities.values()).map((group) => {
        const identity = primaryNormativeIdentity(group[0]);
        return identity
          ? `${identity.kind}${identity.qualifier === "acuerdo" ? " acuerdo" : ""} ${identity.number}${identity.year ? `/${identity.year}` : ""}${group[0].metadata?.jurisdiccion ? ` (${group[0].metadata.jurisdiccion})` : ""}`
          : group[0].referencia;
      });
      return { targets: [], clarification: `La consulta menciona el artículo ${pair.article}, pero hay varias identidades documentales compatibles (${Array.from(new Set(alternatives)).join("; ")}). Indicá el año o la jurisdicción para no elegir una disposición arbitrariamente.` };
    }
    const sameIdentity = Array.from(identities.values())[0] || [];
    const distinctContents = new Set(sameIdentity.map((chunk) => getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text));
    if (distinctContents.size > 1) {
      return { targets: [], clarification: `La fuente contiene más de una versión del artículo ${pair.article} de la misma norma. No seleccionaré una versión arbitrariamente.` };
    }
    if (!extractVerbatimArticleContent(sameIdentity[0], pair.article)) {
      return { targets: [], clarification: `La fuente identifica el artículo ${pair.article}, pero el registro no permite aislar su disposición principal del contenido agrupado. No lo presentaré como texto verificado.` };
    }
    targets.push({ ...pair, chunk: sameIdentity[0] });
  }
  return targets.length === uniqueAssociations.length ? { targets: Array.from(new Map(targets.map((target) => [
    `${normativeIdentityKey(target.norm)}|${target.article}|${target.chunk.id}`, target,
  ])).values()) } : null;
}

function extractNormArticleAssociations(question: string): NormArticleAssociation[] {
  const locatedNorms: Array<{ norm: ReturnType<typeof parseNormativeReferences>[number]; start: number; end: number }> = [];
  const normPattern = /\b(ley(?:\s+(?:nacional|provincial))?|decreto(?:\s*[-–]\s*ley|\s+acuerdo|\s+ecyt)?|dcto\.?\s*acdo\.?|resoluci[oó]n(?:\s+(?:nacional|provincial))?)\s*(?:(?:n(?:ro)?|numero)\s*(?:[º°ª]\.?|\.\s*[º°ª]?|)?\s*)?(\d[\d.]*(?:\s*\/\s*\d{2,4})?)/gi;
  let normMatch: RegExpExecArray | null;
  while ((normMatch = normPattern.exec(question)) !== null) {
    const norm = parseNormativeReferences(normMatch[0])[0];
    if (norm) locatedNorms.push({ norm, start: normMatch.index, end: normMatch.index + normMatch[0].length });
  }
  if (!locatedNorms.length) return [];
  if (locatedNorms.length === 1) return extractArticleNumbersFromQuery(question).map((article) => ({ norm: locatedNorms[0].norm, article }));

  const associations: NormArticleAssociation[] = [];
  const articlePattern = /\b(?:art(?:í|i)culos?|arts?)\.?\s*(\d+(?:\s*(?:,|y|e)\s*\d+)*)/gi;
  let articleMatch: RegExpExecArray | null;
  while ((articleMatch = articlePattern.exec(question)) !== null) {
    const articleNumbers = articleMatch[1].match(/\d+/g) || [];
    const articleStart = articleMatch.index;
    const articleEnd = articleStart + articleMatch[0].length;
    const followingNorm = locatedNorms.find((located) => located.start >= articleEnd
      && located.start - articleEnd <= 40
      && /^\s*(?:(?:de|del)\s+(?:la\s+|el\s+)?|de\s+)?$/i.test(question.slice(articleEnd, located.start)));
    const ranked = locatedNorms.map((located) => ({
      ...located,
      distance: located.start >= articleEnd ? located.start - articleEnd : located.end <= articleStart ? articleStart - located.end : 0,
    })).sort((a, b) => a.distance - b.distance);
    const nearest = followingNorm || ranked[0];
    if (!nearest || (!followingNorm && ranked[0]?.distance > 100)) continue;
    if (!followingNorm && ranked[1]?.distance === ranked[0]?.distance && normativeIdentityKey(ranked[1].norm) !== normativeIdentityKey(ranked[0].norm)) continue;
    for (const article of articleNumbers) associations.push({ norm: nearest.norm, article });
  }
  return associations;
}

function isNormReferencedAsModifier(question: string, norm: ReturnType<typeof parseNormativeReferences>[number]): boolean {
  const modifierReferences = /\bmodificad[oa]s?\s+por\s+(?:el\s+)?((?:ley(?:\s+(?:nacional|provincial))?|decreto(?:\s*[-–]\s*ley|\s+acuerdo|\s+ecyt)?|resoluci[oó]n(?:\s+(?:nacional|provincial))?)\s*(?:(?:n(?:ro)?|numero)\s*(?:[º°ª]\.?|\.\s*[º°ª]?|)?\s*)?\d[\d.]*(?:\s*\/\s*\d{2,4})?)/gi;
  let match: RegExpExecArray | null;
  while ((match = modifierReferences.exec(question)) !== null) {
    if (parseNormativeReferences(match[1]).some((candidate) => normativeIdentityKey(candidate) === normativeIdentityKey(norm))) return true;
  }
  return false;
}

function articleMatches(chunk: LocalChunk, articleNumber: string, role: "original" | "modifier" = "original"): boolean {
  if (!articleNumber) return false;

  const target = normalizeText(articleNumber);
  if (role === "modifier") {
    return normalizeText(String(chunk.metadata?.articulo_modificatorio || "")) === target;
  }
  const article = normalizeText(chunk.articulo || "");
  const refs = chunk.articleRefs.map((ref) => normalizeText(ref));

  return article === target || refs.includes(target);
}

function chunkMatchesNormativeArticle(chunk: LocalChunk, norm: ReturnType<typeof parseNormativeReferences>[number], articleNumber: string): boolean {
  const role = chunkNormativeReferenceRole({
    sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
    jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
  }, norm);
  if (!role) return false;
  return articleMatches(chunk, articleNumber, role === "modifier" ? "modifier" : "original");
}

function isGenericLicenseArticle(chunk: LocalChunk): boolean {
  if (chunk.dominio !== "licencias") return false;

  return [
    "1",
    "2",
    "3",
    "4",
    "11",
    "15",
    "34",
    "47",
    "57",
    "62",
    "63",
    "64",
    "65",
  ].includes(String(chunk.articulo || ""));
}

function isGenericStatuteArticle(chunk: LocalChunk): boolean {
  if (chunk.dominio !== "estatuto") return false;

  return ["1", "2", "3", "4"].includes(String(chunk.articulo || ""));
}

function queryIsGeneral(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("alcance") ||
    text.includes("regimen") ||
    text.includes("general") ||
    text.includes("titular") ||
    text.includes("interino") ||
    text.includes("suplente") ||
    text.includes("derecho a las licencias") ||
    text.includes("quienes tienen derecho")
  );
}

function isClimateQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const compact = text.replace(/\s+/g, "");

  return (
    text.includes("razones climaticas") ||
    text.includes("razon climatica") ||
    text.includes("fenomeno meteorologico") ||
    text.includes("fenomenos meteorologicos") ||
    text.includes("meteorolog") ||
    text.includes("fuerza mayor") ||
    text.includes("caso fortuito") ||
    text.includes("inundacion") ||
    text.includes("crecida") ||
    text.includes("corte de camino") ||
    text.includes("imposibilidad material") ||
    text.includes("acceso interrumpido") ||
    text.includes("lluvia") ||
    text.includes("temporal") ||
    text.includes("tormenta") ||
    compact.includes("climatic") ||
    compact.includes("climtic") ||
    compact.includes("clim")
  );
}

function isIllnessDuringWorkQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const mentionsIllness =
    text.includes("enferme") ||
    text.includes("enfermo") ||
    text.includes("enfermedad") ||
    text.includes("fiebre") ||
    text.includes("gripe") ||
    text.includes("resfrio");
  const mentionsWorkContext =
    text.includes("trabaj") ||
    text.includes("escuela") ||
    text.includes("hora de labor") ||
    text.includes("durante la jornada");
  const mentionsLeaving =
    text.includes("retir") ||
    text.includes("me fui") ||
    text.includes("tuve que salir") ||
    text.includes("salir del trabajo");

  return mentionsIllness && mentionsWorkContext && mentionsLeaving;
}

function isUnjustifiedAbsenceQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("abandono de servicio") ||
    text.includes("sin justificar") ||
    text.includes("no justific") ||
    text.includes("inasistencia injustificada") ||
    text.includes("inasistencias injustificadas") ||
    text.includes("ausencia injustificada") ||
    text.includes("ausencias injustificadas") ||
    text.includes("falta injustificada") ||
    text.includes("faltas injustificadas") ||
    text.includes("falto 6") ||
    text.includes("falte 6") ||
    text.includes("falt 6") ||
    text.includes("seis dias") ||
    text.includes("seis dias laborales") ||
    text.includes("6 dias") ||
    text.includes("6 dias laborales")
  );
}

function isMaternityQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const compact = text.replace(/\s+/g, "");

  const isFamilyCareContext =
    (text.includes("madre") ||
      text.includes("padre") ||
      text.includes("hijo") ||
      text.includes("familiar") ||
      text.includes("grupo familiar")) &&
    (text.includes("enferm") ||
      text.includes("accident") ||
      text.includes("cuid") ||
      text.includes("atencion") ||
      text.includes("asistencia"));

  if (isFamilyCareContext) return false;

  return (
    text.includes("maternidad") ||
    text.includes("embarazo") ||
    text.includes("embarazada") ||
    text.includes("parto") ||
    text.includes("prenatal") ||
    text.includes("postnatal") ||
    text.includes("prematuro") ||
    text.includes("soy mama") ||
    text.includes("soy mam") ||
    text.includes("mama") ||
    text.includes("mam") ||
    text.includes("madre") ||
    text.includes("voy a ser mama") ||
    text.includes("voy a ser mam") ||
    text.includes("licencia para madre") ||
    text.includes("licencia por ser mama") ||
    compact.includes("soymam") ||
    compact.includes("licenciaparamam")
  );
}

function isPaternityQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  if (/guarda con fines de adopcion|adopcion/.test(text) && !/nacimiento|paternidad|progenitor varon/.test(text)) return false;
  return /\bpaternidad\b|\bprogenitor varon\b|\b(?:licencia por nacimiento|por nacimiento)\b|\bnacimiento (?:de )?(?:hijo|hija|hijo\/a)\b|\bmi hijo nacio\b|\bnacio mi hijo\b/.test(text);
}

function isSimplePaternityAnswerQuery(pregunta: string): boolean {
  const normalized = normalizeText(pregunta);
  return isPaternityQuestion(pregunta)
    && extractArticleNumbersFromQuery(pregunta).length <= 1
    && parseNormativeReferences(pregunta).length <= 1
    && !/\b(?:compar|diferencias?|entre|versus|vs)\w*/.test(normalized)
    && !/guarda con fines de adopcion|adopcion/.test(normalized);
}

function isFamilyCareQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const mentionsFamily =
    text.includes("grupo familiar") ||
    text.includes("familiar enfermo") ||
    text.includes("familiar accidentado") ||
    text.includes("atencion familiar") ||
    text.includes("cuidar a mi madre") ||
    text.includes("cuidar mi madre") ||
    text.includes("cuidar a mi padre") ||
    text.includes("cuidar mi padre") ||
    text.includes("cuidar a mi hijo") ||
    text.includes("cuidar mi hijo");

  if (mentionsFamily) return true;

  const mentionsRelative =
    text.includes("madre") || text.includes("padre") || text.includes("hijo");
  const mentionsCare =
    text.includes("enferm") ||
    text.includes("accident") ||
    text.includes("cuid") ||
    text.includes("atencion") ||
    text.includes("asistencia");

  return mentionsRelative && mentionsCare;
}

function isBereavementQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("fallec") ||
    text.includes("murio") ||
    text.includes("muerte") ||
    text.includes("duelo") ||
    text.includes("sepelio")
  );
}

function isLongTreatmentQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("largo tratamiento") ||
    text.includes("tratamiento prolongado") ||
    text.includes("enfermedad prolongada") ||
    text.includes("afeccion prolongada") ||
    text.includes("reposo prolongado") ||
    text.includes("varios meses") ||
    (text.includes("enfermedad") && text.includes("meses"))
  );
}

function hasShortTreatmentHealthSignal(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("gripe") ||
    text.includes("fiebre") ||
    text.includes("resfrio") ||
    text.includes("enfermedad") ||
    text.includes("enfermo") ||
    text.includes("enferma") ||
    text.includes("certificado medico") ||
    text.includes("reposo medico") ||
    text.includes("afeccion") ||
    text.includes("lesion") ||
    text.includes("medico")
  );
}

function isShortTreatmentQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const hasDuration =
    text.includes("pocos dias") ||
    text.includes("un dia") ||
    text.includes("dos dias") ||
    text.includes("tres dias") ||
    text.includes("1 dia") ||
    text.includes("2 dias") ||
    text.includes("3 dias");

  if (!hasShortTreatmentHealthSignal(pregunta)) return false;
  if (isLongTreatmentQuestion(pregunta)) return false;

  return Boolean(
    hasDuration ||
      text.includes("corto tratamiento") ||
      text.includes("afeccion comun") ||
      hasShortTreatmentHealthSignal(pregunta)
  );
}

function isExamLicenseQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("examen") ||
    text.includes("rendir") ||
    text.includes("mesa examinadora")
  );
}

function isBloodDonationQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  return (
    text.includes("donacion de sangre") ||
    text.includes("donar sangre") ||
    text.includes("done sangre") ||
    text.includes("doné sangre") ||
    text.includes("donante de sangre")
  );
}

function isTrainingLicenseQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  if (isExamLicenseQuestion(pregunta) || isBloodDonationQuestion(pregunta)) {
    return false;
  }

  return (
    text.includes("capacitacion") ||
    text.includes("perfeccionamiento") ||
    text.includes("congreso") ||
    text.includes("curso") ||
    text.includes("taller") ||
    text.includes("conferencia") ||
    text.includes("simposio") ||
    text.includes("actualizacion profesional")
  );
}

function getSpecificLicenseArticle(pregunta: string): string | null {
  const requestedArticles = extractArticleNumbersFromQuery(pregunta);
  if (requestedArticles.length > 1) return null;
  const text = normalizeText(pregunta);
  if (/\brazones? particulares\b/.test(text) && /\basuntos? particulares\b/.test(text)) return null;
  const explicitArticle = pregunta.match(/\b(?:art(?:i|í)culo|art)\.?\s*(\d+)\b/i)?.[1];
  if (explicitArticle) return explicitArticle;
  if (/\brazones? particulares\b/.test(text)) return "52";
  if (/\basuntos? particulares\b/.test(text)) return "45";
  if (isLongTreatmentQuestion(pregunta)) return "20";
  if (isShortTreatmentQuestion(pregunta)) return "16";
  if (isFamilyCareQuestion(pregunta)) return "30";
  if (isExamLicenseQuestion(pregunta)) return "35";
  if (isTrainingLicenseQuestion(pregunta)) return "41";
  if (isGremialRepresentationLicenseQuestion(pregunta)) return "40";
  if (isClimateQuestion(pregunta)) return "49";
  if (/\b(?:festividad(?:es)? religiosa(?:s)?|credo no catolico|religiones? no catolicas?)\b/.test(text)) return "55";
  return null;
}

function isAmbiguousParticularLicenseQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  if (!/\bparticular(?:es)?\b/.test(text)) return false;
  if (/\brazones? particulares\b/.test(text) && /\basuntos? particulares\b/.test(text)) return false;
  if (/\brazones? particulares\b|\basuntos? particulares\b/.test(text)) return false;
  const article = pregunta.match(/\b(?:art(?:i|í)culo|art)\.?\s*(\d+)\b/i)?.[1];
  return article !== "45" && article !== "52";
}

function isSuperpositionQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const compact = text.replace(/\s+/g, "");

  return (
    text.includes("superposicion") ||
    text.includes("superposicin") ||
    text.includes("superposici") ||
    text.includes("superpuesto") ||
    text.includes("superpuesta") ||
    compact.includes("superposicion") ||
    compact.includes("superposicin") ||
    compact.includes("superposici")
  );
}

function isGenericLicenseQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  if (isPaternityQuestion(pregunta)) return false;
  const tokens = tokenize(text);

  const genericPatterns = [
    "quiero saber sobre licencia",
    "quiero saber de licencia",
    "quiero saber sobre tema de licencia",
    "tema de licencia",
    "sobre tema de licencia",
    "licencia de la",
    "licencia del",
    "licencia para",
    "sobre licencia",
  ];

  const hasGenericPattern = genericPatterns.some((pattern) =>
    text.includes(pattern)
  );

  const hasOnlyGenericTokens =
    tokens.includes("licencia") &&
    tokens.length <= 7 &&
    !tokens.some((token) =>
      [
        "maternidad",
        "embarazo",
        "embarazada",
        "mama",
        "mam",
        "madre",
        "enfermedad",
        "corto",
        "largo",
        "tratamiento",
        "capacitacion",
        "climatica",
        "climaticas",
        "clima",
        "superposicion",
        "superposicin",
        "superposici",
        "familiar",
        "duelo",
        "fallecimiento",
        "examen",
        "particulares",
        "maternidad",
        "lactancia",
      ].includes(token)
    );

  const hasSpecificKeyword =
    isMaternityQuestion(pregunta) ||
    isClimateQuestion(pregunta) ||
    isUnjustifiedAbsenceQuestion(pregunta) ||
    text.includes("enfermedad") ||
    text.includes("corto tratamiento") ||
    text.includes("largo tratamiento") ||
    text.includes("capacitacion") ||
    text.includes("capacitaci") ||
    text.includes("perfeccionamiento") ||
    isSuperpositionQuestion(pregunta) ||
    text.includes("familiar") ||
    text.includes("duelo") ||
    text.includes("fallecimiento") ||
    text.includes("examen") ||
    text.includes("medica") ||
    text.includes("medico") ||
    text.includes("enfermedad") ||
    text.includes("salud") ||
    text.includes("tratamiento") ||
    text.includes("congreso") ||
    text.includes("conferencia") ||
    text.includes("simposio") ||
    text.includes("taller") ||
    text.includes("curso") ||
    text.includes("violencia") ||
    text.includes("donacion") ||
    text.includes("razones particulares") ||
    text.includes("grupo familiar") ||
    text.includes("lactancia") ||
    text.includes("matrimonio");

  return (hasGenericPattern || hasOnlyGenericTokens) && !hasSpecificKeyword;
}


function isGenericTeacherQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  const tokens = tokenize(text);
  const compact = text.replace(/\s+/g, "");

  const genericPatterns = [
    "docente",
    "docentes",
    "cargo docente",
    "cargos docentes",
    "quiero saber sobre docente",
    "quiero saber de docente",
    "tema docente",
    "sobre docente",
  ];

  const hasGenericPattern = genericPatterns.some((pattern) => text === pattern);

  const hasOnlyGenericTokens =
    tokens.length > 0 &&
    tokens.length <= 3 &&
    tokens.every((token) =>
      [
        "docente",
        "docentes",
        "cargo",
        "cargos",
        "profesor",
        "profesora",
        "maestro",
        "maestra",
      ].includes(token)
    );

  const hasSpecificKeyword =
    text.includes("interino") ||
    text.includes("interinos") ||
    text.includes("suplente") ||
    text.includes("suplentes") ||
    text.includes("titular") ||
    text.includes("titulares") ||
    text.includes("licencia") ||
    text.includes("licencias") ||
    text.includes("estatuto") ||
    text.includes("cobertura") ||
    text.includes("asamblea") ||
    text.includes("cabecera") ||
    text.includes("funcion") ||
    text.includes("funciones") ||
    text.includes("director") ||
    text.includes("secretario") ||
    compact.includes("maestrogrado");

  return (hasGenericPattern || hasOnlyGenericTokens) && !hasSpecificKeyword;
}

function isStandaloneGreeting(pregunta: string): boolean {
  return /^(hola|buen dia|buenos dias|buenas tardes|buenas noches|saludos|hola sidca)$/.test(normalizeText(pregunta));
}

function isIncompleteTeacherComparisonQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  const asksDifference =
    text.includes("diferencia") ||
    text.includes("diferencias") ||
    text.includes("distingue") ||
    text.includes("comparar");

  if (!asksDifference) return false;

  const mentionsTeacher =
    text.includes("docente") ||
    text.includes("maestro") ||
    text.includes("profesor");

  const mentionsOneStatus =
    text.includes("suplente") ||
    text.includes("interino") ||
    text.includes("titular");

  const statusCount = ["suplente", "interino", "titular"].reduce(
    (acc, status) => acc + (text.includes(status) ? 1 : 0),
    0
  );

  const endsWithGenericTeacher =
    text.endsWith("y un docente") ||
    text.endsWith("y una docente") ||
    text.endsWith("y docente") ||
    text.endsWith("con un docente") ||
    text.endsWith("con una docente");

  return mentionsTeacher && mentionsOneStatus && (statusCount < 2 || endsWithGenericTeacher);
}

function isMedicalLicenseAfterAppointmentQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  const compact = text.replace(/\s+/g, "");

  const mentionsMedicalLicense =
    text.includes("licencia medica") ||
    text.includes("licencia mdica") ||
    text.includes("licencia por enfermedad") ||
    text.includes("licencia de salud") ||
    text.includes("certificado medico") ||
    text.includes("certificado mdico") ||
    text.includes("carpeta medica") ||
    text.includes("carpeta mdica") ||
    (text.includes("licencia") &&
      (text.includes("medica") ||
        text.includes("mdica") ||
        text.includes("mdico") ||
        text.includes("medic") ||
        text.includes("mdic") ||
        compact.includes("licenciamdica") ||
        compact.includes("licenciamedica") ||
        text.includes("salud") ||
        text.includes("enfermedad") ||
        text.includes("enfermo") ||
        text.includes("enferma")));

  const mentionsAppointmentOrPosition =
    text.includes("optado") ||
    text.includes("opte") ||
    text.includes("optar") ||
    text.includes("opcion") ||
    text.includes("tomar cargo") ||
    text.includes("tome cargo") ||
    text.includes("tomado un cargo") ||
    text.includes("haber tomado") ||
    text.includes("designado") ||
    text.includes("designacion") ||
    text.includes("alta") ||
    text.includes("cargo docente") ||
    text.includes("cargo");

  const namesAppointmentEvent = /\b(?:haber optado|opto por|opte por|optar por|tomar posesion|tomo posesion|haber tomado posesion|tomar cargo|tome cargo|haber tomado un cargo|designad[oa]|designacion|alta en el cargo|asumir el cargo)\b/.test(text);
  const asksTemporalRelation = /\b(?:a partir de|desde que|desde el momento|despues de|luego de|plazo minimo entre|cuanto tiempo despues|cuantos dias despues)\b/.test(text);
  const asksMinimumTime = /\b(?:cuantos dias|cuanto tiempo|desde cuando|a partir de cuando|plazo minimo|antiguedad minima)\b/.test(text);

  return mentionsMedicalLicense && mentionsAppointmentOrPosition && namesAppointmentEvent && asksTemporalRelation && asksMinimumTime;
}


type ServiceExpansion = {
  triggers: string[];
  terms: string[];
  preferredIds: string[];
};

const SERVICE_EXPANSIONS: ServiceExpansion[] = [
  {
    triggers: ["servicios de la app", "servicios tiene la app", "qué servicios tiene la app", "secciones principales de la app", "secciones principales app", "qué puedo hacer en la app"],
    terms: ["app sidca secciones nosotros informacion asesoramiento beneficios servicios institucionales"],
    preferredIds: ["sidca_servicios_home_resumen"],
  },
  {
    triggers: ["contacto", "whatsapp", "telefono", "numero", "número", "sede", "direccion", "dirección", "donde queda sidca"],
    terms: ["medios de contacto whatsapp telefono sede central ayacucho 227"],
    preferredIds: ["sidca_contactos_institucionales"],
  },
  {
    triggers: ["turismo", "viajes", "viaje", "paseo", "paseos", "paquete", "paquetes", "reserva de turismo", "consulto por viajes"],
    terms: ["turismo viajes paquetes reservas sidca turismo whatsapp"],
    preferredIds: ["sidca_turismo_viajes", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["casa del docente", "casa docente", "hospedaje", "alojamiento", "lavalle 815"],
    terms: ["casa del docente hospedaje lavalle 815 reserva whatsapp"],
    preferredIds: ["sidca_casa_docente", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["predio", "predio recreativo", "predio deportivo", "banda de varela", "cancha", "voley", "vóley", "futbol", "fútbol"],
    terms: ["predio recreativo deportivo cultural banda de varela cancha futbol voley"],
    preferredIds: ["sidca_predio_recreativo"],
  },
  {
    triggers: ["convenio", "convenios", "red de convenios", "comercios", "comercios adheridos", "descuentos", "credencial para convenio"],
    terms: ["red de convenios comercios adheridos descuentos credencial digital"],
    preferredIds: ["sidca_red_convenios", "sidca_credencial_afiliado", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["hotel", "hoteles", "hoteleria", "hotelería", "hoteleria interprovincial", "hoteles interprovinciales"],
    terms: ["convenio interprovincial hoteleros hoteleria interprovincial whatsapp"],
    preferredIds: ["sidca_red_convenios", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["cursos aprobados", "curso aprobado", "capacitaciones aprobadas", "capacitacion aprobada", "cursos que aprobe", "capacitaciones que aprobe"],
    terms: ["cursos aprobados informacion capacitaciones cursos disponibles registro asistencia"],
    preferredIds: ["sidca_capacitaciones"],
  },
  {
    triggers: ["capacitaciones", "capacitacion", "capacitación", "cursos disponibles", "curso disponible", "inscribo a un curso", "inscripcion a curso", "inscripción a curso", "aula virtual", "registro de asistencia", "secretaria de capacitacion", "secretaría de capacitación"],
    terms: ["capacitaciones cursos disponibles aula virtual secretaria de capacitacion whatsapp inscripcion registro asistencia"],
    preferredIds: ["sidca_capacitaciones", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["certificado", "certificados", "entrega de certificados", "retiro de certificados", "curso aprobado", "imprimir certificado", "constancia de asistencia presencial", "constancias de asistencia presencial"],
    terms: ["certificados cursos aprobados entrega de certificados whatsapp"],
    preferredIds: ["sidca_certificados", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["enlaces", "enlaces utiles", "enlaces útiles", "mi catamarca", "directorio", "contactos docentes", "simulador de sueldo", "junta", "medicina laboral", "recursos humanos"],
    terms: ["red de contactos informacion docente mi catamarca directorio simulador sueldo junta medicina laboral recursos humanos"],
    preferredIds: ["sidca_enlaces_utilidad"],
  },
  {
    triggers: ["asesoramiento gremial", "gremial", "paritarias", "escala salarial", "reclamo administrativo", "reclamos administrativos"],
    terms: ["asesoramiento gremial paritarias escala salarial reclamos presentaciones administrativas whatsapp"],
    preferredIds: ["sidca_asesoramiento_gremial", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["asesoramiento legal", "legal", "juridico", "jurídico", "departamento juridico", "departamento jurídico", "leyes", "decretos", "resoluciones", "normativa"],
    terms: ["asesoramiento legal juridico normativas leyes decretos resoluciones departamento juridico whatsapp"],
    preferredIds: ["sidca_asesoramiento_legal", "sidca_contactos_institucionales"],
  },
  {
    triggers: [
      "en que parte de la app",
      "en qué parte de la app",
      "donde ingreso en la app",
      "dónde ingreso en la app",
      "donde debo ingresar",
      "dónde debo ingresar",
      "donde buscar en la app",
      "dónde buscar en la app",
      "buscar decretos",
      "buscar los decretos",
      "decretos de titularizacion",
      "decretos de titularización",
      "decretos de titularizaci",
      "normativa de titularizacion",
      "normativa de titularización",
    ],
    terms: [
      "app asesoramiento legal decretos resoluciones normativa titularizacion oficina gestion tramites documentacion",
      "legal decretos resoluciones otras disposiciones oficina gestion titularizacion",
    ],
    preferredIds: ["sidca_asesoramiento_legal", "sidca_oficina_gestion", "sidca_contactos_institucionales"],
  },
  {
    triggers: [
      "oficina de gestion",
      "oficina gestión",
      "oficina de gestión",
      "oficina gestion",
      "oficina gesti",
      "oficina de gesti",
      "oficina de gesti n",
      "gesti n",
      "gestion expediente",
      "gestión expediente",
      "gesti expediente",
      "gesti n expediente",
      "gestion de expedientes",
      "gestión de expedientes",
      "gesti de expedientes",
      "gesti n de expedientes",
      "formularios institucionales",
      "formulario institucional",
      "presentar documentacion",
      "presentar documentación",
      "presentar documentaci",
      "presentar documentaci n",
      "tramites del sindicato",
      "trámites del sindicato",
      "tr mites del sindicato",
      "consulta dni",
      "titularizacion",
      "titularización",
      "titularizaci",
      "titularizaci n",
    ],
    terms: [
      "oficina gestion formularios institucionales documentacion tramites gestion expedientes consulta dni titularizacion whatsapp",
      "oficina gesti formularios documentaci tramites gesti expedientes consulta dni titularizaci whatsapp",
    ],
    preferredIds: ["sidca_oficina_gestion", "sidca_contactos_institucionales"],
  },
  {
    triggers: ["credencial", "credencial digital", "credencial de afiliado"],
    terms: ["credencial digital afiliado beneficios convenios"],
    preferredIds: ["sidca_credencial_afiliado", "sidca_red_convenios"],
  },
  {
    triggers: ["soporte", "soporte tecnico", "soporte técnico", "problema con la app", "app no funciona"],
    terms: ["soporte tecnico whatsapp app"],
    preferredIds: ["sidca_contactos_institucionales"],
  },
  {
    triggers: ["afiliado adherente", "adherente", "cuota adherente", "cuotas adherentes"],
    terms: ["afiliado adherente whatsapp cuotas adherentes"],
    preferredIds: ["sidca_contactos_institucionales"],
  },
  {
    triggers: ["radio", "sidca radio"],
    terms: ["sidca radio whatsapp"],
    preferredIds: ["sidca_contactos_institucionales"],
  },
  {
    triggers: ["sala de reuniones", "reuniones", "meet"],
    terms: ["sala de reuniones app informacion"],
    preferredIds: ["sidca_sala_reuniones", "sidca_contactos_institucionales"],
  },
];

function getServiceItemId(chunk: LocalChunk): string {
  return normalizeText(getObjectField(chunk.raw, ["id"]) || "");
}

function getMatchedServiceExpansions(pregunta: string): ServiceExpansion[] {
  const normalizedPregunta = normalizeText(pregunta);
  const preguntaTokens = tokenize(normalizedPregunta);

  return SERVICE_EXPANSIONS.filter((item) =>
    item.triggers.some((trigger) =>
      triggerMatchesQuery(trigger, normalizedPregunta, preguntaTokens)
    )
  );
}

function isServicesQuestion(pregunta: string): boolean {
  const text = normalizeText(pregunta);

  if (/\bconstancias?\b/.test(text) && /asistencia presencial/.test(text)) return true;

  const mentionsLicense =
    text.includes("licencia") ||
    text.includes("licencias") ||
    text.includes("regimen de licencias");

  const isCertificateMedical = isMedicalCertificateQuestion(pregunta);

  const matched = getMatchedServiceExpansions(pregunta);

  if (isGremialAdviceServiceQuestion(pregunta) || isAppNavigationServicesQuestion(pregunta)) {
    return true;
  }

  const isBrokenOfficeManagementQuery =
    text.includes("oficina") &&
    (text.includes("gestion") ||
      text.includes("gesti") ||
      text.includes("formulario") ||
      text.includes("documentacion") ||
      text.includes("documentaci") ||
      text.includes("tramite") ||
      text.includes("tramites") ||
      text.includes("consulta dni") ||
      text.includes("titularizacion") ||
      text.includes("titularizaci"));

  if (!matched.length && !isBrokenOfficeManagementQuery) return false;

  const serviceIntent =
    text.includes("contacto") ||
    text.includes("whatsapp") ||
    text.includes("telefono") ||
    text.includes("numero") ||
    text.includes("número") ||
    text.includes("comunicarme") ||
    text.includes("asesoramiento") ||
    text.includes("gremial") ||
    text.includes("sindicato") ||
    text.includes("sidca") ||
    text.includes("donde") ||
    text.includes("a quien") ||
    text.includes("con quien") ||
    text.includes("consulto") ||
    text.includes("consulta") ||
    text.includes("inscrib") ||
    text.includes("reserva") ||
    text.includes("ver") ||
    text.includes("ubicacion") ||
    text.includes("ubicación") ||
    text.includes("oficina") ||
    text.includes("servicio") ||
    text.includes("beneficio") ||
    text.includes("app") ||
    text.includes("sede") ||
    text.includes("direccion") ||
    text.includes("dirección") ||
    text.includes("aula virtual") ||
    text.includes("mi catamarca") ||
    text.includes("simulador") ||
    text.includes("entrega de certificados") ||
    text.includes("retiro de certificados") ||
    text.includes("casa del docente") ||
    text.includes("turismo") ||
    text.includes("viajes") ||
    text.includes("hotel") ||
    text.includes("convenio") ||
    text.includes("predio") ||
    text.includes("soporte");

  if (isCertificateMedical) return false;

  if (mentionsLicense && !serviceIntent) return false;

  return true;
}

function collectPreferredServiceChunks(
  chunks: LocalChunk[],
  pregunta: string,
  maxResults: number
): LocalChunk[] {
  const matched = getMatchedServiceExpansions(pregunta);
  const preferredIds = Array.from(
    new Set(matched.flatMap((item) => item.preferredIds).map(normalizeText))
  );
  const isCertificateRequest = /\bcertificados?\b/.test(normalizeText(pregunta)) && !isMedicalCertificateQuestion(pregunta);
  if (isCertificateRequest) {
    const certificateId = normalizeText("sidca_certificados");
    const contactId = normalizeText("sidca_contactos_institucionales");
    preferredIds.splice(0, preferredIds.length, ...[certificateId, contactId].filter((id) => preferredIds.includes(id)));
  }

  if (!preferredIds.length) return [];

  const selected: LocalChunk[] = [];

  for (const preferredId of preferredIds) {
    const chunk = chunks.find(
      (item) => item.dominio === "servicios" && getServiceItemId(item) === preferredId
    );

    if (chunk) uniquePushChunk(selected, chunk);
    if (selected.length >= maxResults) break;
  }

  return selected.slice(0, maxResults);
}

function scoreChunk(
  chunk: LocalChunk,
  pregunta: string,
  dominio: DominioBackend,
  contrastText = ""
): number {
  if (chunk.dominio !== dominio) return -1000;

  const comparativeNorms = /\b(compar|diferencia|entre|versus|vs\.?|ambos|diferentes|modific|reemplaz|relacion|relaci[oó]n)\b/i.test(pregunta);
  const normalizedQuestion = normalizeText(pregunta);
  const explicitCenter = /centros? educativos?/.test(normalizedQuestion);
  const explicitGarden = /jardines? maternales?|pasitos cuidados?/.test(normalizedQuestion);
  const sourceIdNormalized = normalizeText(`${chunk.sourceId || ""} ${chunk.filename}`);
  const explicitCommonSchool = /escuela comun|escuela primaria|escuela secundaria/.test(normalizedQuestion);
  if (explicitCenter && !explicitGarden && !sourceIdNormalized.includes("centros educativos")) return -100000;
  if (explicitGarden && !explicitCenter && !sourceIdNormalized.includes("jardines maternales")) return -100000;
  if (explicitCommonSchool && sourceIdNormalized.includes("centros educativos")) return -100000;
  if (explicitCommonSchool && sourceIdNormalized.includes("jardines maternales")) return -100000;
  const normativeQuery = !comparativeNorms && /\b(?:ley|decreto(?:[- ]ley)?|resoluci[oó]n)\s*(?:n(?:ro)?[º°.]?\s*)?\d[\d.]*(?:\s*\/\s*\d{2,4})?/i.test(pregunta);
  const requestedArticle = extractArticleNumbersFromQuery(pregunta).length > 0;
  if (normativeQuery || requestedArticle) {
    const normativeHit = rankNormative([{
      sourceId: chunk.sourceId || chunk.filename,
      source: chunk.referencia,
      norm: chunk.norma || chunk.referencia,
      article: chunk.articulo,
      jurisdiction: String(chunk.metadata?.jurisdiccion || ""),
      domain: chunk.dominio,
      title: chunk.titulo,
      text: chunk.text,
      status: String(chunk.metadata?.estado_vigencia || ""),
      metadata: chunk.metadata,
    } as RagChunk], pregunta);
    if (!normativeHit.length) return -100000;
  }

  const lexicalQuestion = [pregunta, contrastText].filter(Boolean).join(" ");
  const expanded = expandQuestion(lexicalQuestion, dominio);
  const queryTokens = tokenize(expanded);
  const preguntaTokens = tokenize(lexicalQuestion);
  const expansions = getMatchedExpansions(pregunta, dominio);

  const normalizedPregunta = normalizeText(pregunta);
  const normalizedChunk = normalizeText(chunk.text);
  const normalizedTitle = normalizeText(chunk.titulo || "");
  const normalizedDescription = normalizeText(chunk.descripcion || "");
  const normalizedNivel = normalizeText(chunk.nivel || "");
  const normalizedSeccion = normalizeText(chunk.seccion || "");
  const shortTreatmentQuery =
    dominio === "licencias" &&
    isShortTreatmentQuestion(pregunta) &&
    expansions.some((expansion) =>
      (expansion.preferredArticles || []).includes("16")
    );
  const illnessDuringWorkQuery =
    dominio === "licencias" && isIllnessDuringWorkQuestion(pregunta);
  const examQuery = dominio === "licencias" && isExamLicenseQuestion(pregunta);
  const bloodDonationQuery =
    dominio === "licencias" && isBloodDonationQuestion(pregunta);
  const trainingQuery =
    dominio === "licencias" && isTrainingLicenseQuestion(pregunta);

  const chunkSearchText = normalizeText(
    [
      chunk.filename,
      chunk.titulo,
      chunk.descripcion,
      chunk.articulo,
      chunk.otorgante,
      chunk.interviniente,
      chunk.seccion,
      chunk.nivel,
      chunk.tipo,
      chunk.text,
    ]
      .filter(Boolean)
      .join("\n")
  );

  let score = 0;

  for (const token of queryTokens) {
    if (chunkSearchText.includes(token)) {
      score += token.length >= 9 ? 5 : token.length >= 6 ? 4 : 2;
    }
  }

  for (const token of preguntaTokens) {
    if (normalizedTitle.includes(token)) score += 12;
    if (normalizedDescription.includes(token)) score += 14;
    if (normalizedChunk.includes(token)) score += 4;
    if (normalizedNivel.includes(token)) score += 18;
    if (normalizedSeccion.includes(token)) score += 8;
  }

  if (normalizedPregunta.length >= 8 && chunkSearchText.includes(normalizedPregunta)) {
    score += 30;
  }

  const articleNumbers = extractArticleNumbersFromQuery(pregunta);

  for (const articleNumber of articleNumbers) {
    if (articleMatches(chunk, articleNumber)) {
      score += 120;
    }
  }

  for (const expansion of expansions) {
    const preferredArticles = expansion.preferredArticles || [];

    if (preferredArticles.some((article) => articleMatches(chunk, article))) {
      score += chunk.kind === "articulo" ? 180 : 105;
    }

    for (const term of expansion.terms) {
      const termTokens = tokenize(term);
      let localMatches = 0;

      for (const token of termTokens) {
        if (chunkSearchText.includes(token)) {
          localMatches++;
        }
      }

      if (localMatches > 0) {
        score += Math.min(localMatches * 4, 55);
      }
    }
  }

  if (shortTreatmentQuery) {
    const isShortTreatmentArticle =
      articleMatches(chunk, "16") || articleMatches(chunk, "17");
    const hasShortTreatmentCategory =
      normalizedTitle.includes("corto tratamiento") ||
      normalizedDescription.includes("corto tratamiento") ||
      normalizedTitle.includes("afecciones comunes") ||
      normalizedDescription.includes("afecciones comunes");

    if (isShortTreatmentArticle) {
      score += chunk.kind === "articulo" ? 420 : 260;
      if (articleMatches(chunk, "16")) {
        score += chunk.kind === "articulo" ? 180 : 100;
      }
    } else if (hasShortTreatmentCategory) {
      score += 180;
    } else {
      score -= 240;
    }
  }

  if (examQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "35")) {
      score += chunk.kind === "articulo" ? 460 : 280;
    } else if (articleMatches(chunk, "36")) {
      score += chunk.kind === "articulo" ? 180 : 110;
    } else if (articleMatches(chunk, "41")) {
      score -= 320;
    }
  }

  if (bloodDonationQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "50")) {
      score += chunk.kind === "articulo" ? 460 : 280;
    } else if (articleMatches(chunk, "51")) {
      score += chunk.kind === "articulo" ? 120 : 80;
    } else if (articleMatches(chunk, "41")) {
      score -= 320;
    }
  }

  if (trainingQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "41")) {
      score += chunk.kind === "articulo" ? 460 : 280;
    } else if (articleMatches(chunk, "34")) {
      score += chunk.kind === "articulo" ? 160 : 100;
    } else if (articleMatches(chunk, "16") || articleMatches(chunk, "17")) {
      score -= 320;
    }
  }

  if (illnessDuringWorkQuery) {
    if (articleMatches(chunk, "18")) {
      score += chunk.kind === "articulo" ? 420 : 260;
    } else {
      score -= 240;
    }
  }

  if (chunk.kind === "resumen") {
    score -= 12;
  }

  if (!queryIsGeneral(pregunta) && isGenericLicenseArticle(chunk)) {
    score -= 35;
  }

  if (!queryIsGeneral(pregunta) && isGenericStatuteArticle(chunk)) {
    score -= 25;
  }

  if (chunk.kind === "articulo") {
    score += 5;
  }

  const isCapacitacionQuery = expansions.some((expansion) =>
    (expansion.preferredArticles || []).includes("41")
  );

  if (
    isCapacitacionQuery &&
    chunk.dominio === "licencias" &&
    chunk.kind === "articulo" &&
    !["34", "41"].includes(String(chunk.articulo || ""))
  ) {
    score -= 220;
  }

  if (
    isCapacitacionQuery &&
    chunk.dominio === "licencias" &&
    chunk.kind === "resumen" &&
    !chunk.articleRefs.includes("41")
  ) {
    score -= 180;
  }

  const climateQuery = dominio === "licencias" && isClimateQuestion(pregunta);

  const longTreatmentQuery =
    dominio === "licencias" && isLongTreatmentQuestion(pregunta);
  const familyCareQuery =
    dominio === "licencias" && isFamilyCareQuestion(pregunta);
  const bereavementQuery =
    dominio === "licencias" && isBereavementQuestion(pregunta);

  if (climateQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "49")) {
      score += chunk.kind === "articulo" ? 360 : 220;
    } else {
      score -= 360;
    }
  }

  if (longTreatmentQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "20")) {
      score += chunk.kind === "articulo" ? 460 : 280;
    } else if (articleMatches(chunk, "21") || articleMatches(chunk, "22")) {
      score += chunk.kind === "articulo" ? 220 : 140;
    } else if (
      ["72", "73", "74", "75", "76"].some((article) =>
        articleMatches(chunk, article)
      )
    ) {
      score -= 320;
    }
  }

  if (familyCareQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "30")) {
      score += chunk.kind === "articulo" ? 460 : 280;
    } else if (articleMatches(chunk, "27")) {
      score -= 320;
    }
  }

  if (bereavementQuery && chunk.dominio === "licencias") {
    if (articleMatches(chunk, "48")) {
      score += chunk.kind === "articulo" ? 460 : 280;
    } else if (articleMatches(chunk, "27") || articleMatches(chunk, "30")) {
      score -= 260;
    }
  }

  const unjustifiedAbsenceQuery =
    dominio === "licencias" && isUnjustifiedAbsenceQuestion(pregunta);

  if (unjustifiedAbsenceQuery && chunk.dominio === "licencias") {
    const isMainAbandonment = articleMatches(chunk, "85") || articleMatches(chunk, "86");
    const isSanctionContext = articleMatches(chunk, "80") || articleMatches(chunk, "84");

    if (isMainAbandonment) {
      score += chunk.kind === "articulo" ? 360 : 220;
    } else if (isSanctionContext) {
      score += chunk.kind === "articulo" ? 220 : 140;
    } else {
      score -= 180;
    }
  }

  const isCoberturasQuery = dominio === "coberturas";
  const isSecundariaQuery =
    normalizedPregunta.includes("secundaria") ||
    normalizedPregunta.includes("secundario") ||
    normalizedPregunta.includes("nivel secundario") ||
    normalizedPregunta.includes("horas catedra");

  const isPrimariaQuery =
    normalizedPregunta.includes("primaria") ||
    normalizedPregunta.includes("primario") ||
    normalizedPregunta.includes("inicial") ||
    normalizedPregunta.includes("nivel inicial") ||
    normalizedPregunta.includes("nivel primario");

  const isCabeceraCeroQuery =
    normalizedPregunta.includes("cabecera cero") ||
    normalizedPregunta.includes("cabecera 0");

  if (isCoberturasQuery) {
    if (normalizedPregunta.includes("cobertura") || normalizedPregunta.includes("coberturas")) {
      if (
        String(chunk.articulo || "") === "Decreto Artículo 1" ||
        String(chunk.articulo || "") === "Decreto Artículo 2"
      ) {
        score += 180;
      }

      if (
        String(chunk.articulo || "") === "ANEXO I Punto 1" ||
        String(chunk.articulo || "") === "ANEXO II Punto 1"
      ) {
        score += 140;
      }
    }

    if (normalizedPregunta.includes("asamblea") || normalizedPregunta.includes("asambleas")) {
      if (
        String(chunk.articulo || "") === "ANEXO I Punto 1" ||
        String(chunk.articulo || "") === "ANEXO II Punto 1"
      ) {
        score += 160;
      }

      if (
        String(chunk.articulo || "") === "Decreto Artículo 1" ||
        String(chunk.articulo || "") === "Decreto Artículo 2"
      ) {
        score += 120;
      }
    }
  }

  const isProcedimientoAsambleaQuery =
    isCoberturasQuery &&
    (normalizedPregunta.includes("procedimiento") ||
      normalizedPregunta.includes("solicitud de cobertura") ||
      normalizedPregunta.includes("pedido de cobertura"));

  if (isProcedimientoAsambleaQuery) {
    if (
      String(chunk.articulo || "") === "ANEXO II Punto 9" ||
      String(chunk.articulo || "") === "ANEXO I Punto 11"
    ) {
      score += 260;
    }

    if (
      String(chunk.articulo || "") === "ANEXO II Punto 1" ||
      String(chunk.articulo || "") === "ANEXO I Punto 1"
    ) {
      score += 130;
    }
  }

  if (isCoberturasQuery && isCabeceraCeroQuery) {
    if (String(chunk.articulo || "") === "ANEXO II Punto 10") {
      score += 220;
    }

    if (String(chunk.articulo || "") === "ANEXO I Punto 12") {
      score += 140;
    }

    if (
      String(chunk.articulo || "") === "ANEXO II Punto 4" ||
      String(chunk.articulo || "") === "ANEXO I Punto 6"
    ) {
      score -= 90;
    }
  }

  if (isCoberturasQuery && isSecundariaQuery) {
    if (
      chunk.nivel === "Secundario" ||
      normalizedNivel.includes("secundario") ||
      normalizedChunk.includes("nivel secundario")
    ) {
      score += 120;
    }

    if (
      chunk.nivel === "Inicial y Primaria" ||
      normalizedNivel.includes("inicial") ||
      normalizedNivel.includes("primaria") ||
      normalizedChunk.includes("nivel inicial") ||
      normalizedChunk.includes("educacion primaria")
    ) {
      score -= 160;
    }
  }

  if (isCoberturasQuery && isPrimariaQuery) {
    if (
      chunk.nivel === "Inicial y Primaria" ||
      normalizedNivel.includes("inicial") ||
      normalizedNivel.includes("primaria") ||
      normalizedChunk.includes("nivel inicial") ||
      normalizedChunk.includes("educacion primaria")
    ) {
      score += 120;
    }

    if (
      chunk.nivel === "Secundario" ||
      normalizedNivel.includes("secundario") ||
      normalizedChunk.includes("nivel secundario")
    ) {
      score -= 100;
    }
  }

  if (dominio === "servicios") {
    const serviceExpansions = getMatchedServiceExpansions(pregunta);
    const serviceId = getServiceItemId(chunk);

    for (const expansion of serviceExpansions) {
      const preferredIds = expansion.preferredIds.map(normalizeText);

      if (preferredIds.includes(serviceId)) {
        score += 340;
      }

      for (const term of expansion.terms) {
        const termTokens = tokenize(term);
        let localMatches = 0;

        for (const token of termTokens) {
          if (chunkSearchText.includes(token)) {
            localMatches++;
          }
        }

        if (localMatches > 0) {
          score += Math.min(localMatches * 8, 90);
        }
      }
    }

    if (normalizedPregunta.includes("whatsapp") || normalizedPregunta.includes("telefono") || normalizedPregunta.includes("contacto")) {
      if (chunkSearchText.includes("whatsapp") || chunkSearchText.includes("wa me")) {
        score += 65;
      }
    }

    if (serviceId === "sidca_contactos_institucionales" && serviceExpansions.length > 0) {
      score += 35;
    }
  }

  return score;
}

function truncateText(text: string, maxLength: number): string {
  const clean = text.replace(/\s+/g, " ").trim();

  if (clean.length <= maxLength) return clean;

  return `${clean.slice(0, maxLength).trim()}...`;
}

function getArticleChunksByRefs(
  allChunks: LocalChunk[],
  dominio: DominioBackend,
  refs: string[]
): LocalChunk[] {
  if (!refs.length) return [];

  const normalizedRefs = refs.map((ref) => normalizeText(ref));

  return allChunks.filter((chunk) => {
    if (chunk.dominio !== dominio) return false;
    if (chunk.kind !== "articulo") return false;

    const article = normalizeText(chunk.articulo || "");

    return normalizedRefs.includes(article);
  });
}

function getResumenChunksByRefs(
  allChunks: LocalChunk[],
  dominio: DominioBackend,
  refs: string[]
): LocalChunk[] {
  if (!refs.length) return [];

  const normalizedRefs = refs.map((ref) => normalizeText(ref));

  return allChunks.filter((chunk) => {
    if (chunk.dominio !== dominio) return false;
    if (chunk.kind !== "resumen") return false;

    return chunk.articleRefs.some((ref) =>
      normalizedRefs.includes(normalizeText(ref))
    );
  });
}

function uniquePushChunk(target: LocalChunk[], chunk: LocalChunk): void {
  const exists = target.some((item) => item.id === chunk.id);

  if (!exists) {
    target.push(chunk);
  }
}

function uniqueInsertChunk(target: LocalChunk[], index: number, chunk: LocalChunk): void {
  const exists = target.some((item) => item.id === chunk.id);

  if (!exists) {
    target.splice(index, 0, chunk);
  }
}

function collectArticleAndSummaryChunks(
  allChunks: LocalChunk[],
  dominio: DominioBackend,
  refs: string[],
  maxResults: number
): LocalChunk[] {
  const selected: LocalChunk[] = [];
  const articleChunks = getArticleChunksByRefs(allChunks, dominio, refs);
  const summaryChunks = getResumenChunksByRefs(allChunks, dominio, refs);

  for (const ref of refs) {
    for (const articleChunk of articleChunks) {
      if (selected.length >= maxResults) return selected;
      if (articleMatches(articleChunk, ref)) {
        uniquePushChunk(selected, articleChunk);
      }
    }

    for (const summaryChunk of summaryChunks) {
      if (selected.length >= maxResults) return selected;
      if (summaryChunk.articleRefs.some((item) => normalizeText(item) === normalizeText(ref))) {
        uniquePushChunk(selected, summaryChunk);
      }
    }
  }

  return selected;
}

async function searchLocalFragments(
  input: ChatbotQueryInput,
  dominio: DominioBackend,
  documentos?: LocalChunk[],
  contrastText = "",
): Promise<LocalChunk[]> {
  const chunks = documentos || (await loadLocalChunks());
  const maxResults = Math.min(Math.max(input.maxResults ?? 5, 1), 8);
  const explicitlyRequestedNorms = Array.from(new Map(parseNormativeReferences(input.pregunta).map((reference) => [
    [reference.kind, reference.number, reference.year || "", reference.qualifier || "", reference.jurisdiction || ""].join("|"), reference,
  ])).values());
  const requestedArticles = extractArticleNumbersFromQuery(input.pregunta);
  const articleAssociations = extractNormArticleAssociations(input.pregunta);
  const asksReasonsAndAffairs = /\brazones? particulares\b/.test(normalizeText(input.pregunta)) && /\basuntos? particulares\b/.test(normalizeText(input.pregunta));
  const withOptionArticleChunks = (base: LocalChunk[]): LocalChunk[] => {
    const mainChunks = Array.from(new Map(base.map((chunk) => [chunk.id, chunk])).values());
    if (!contrastText) return requestedArticles.length > 1 ? mainChunks : mainChunks.slice(0, maxResults);
    const optionArticles = extractArticleNumbersFromQuery(contrastText);
    const optionChunks = optionArticles.flatMap((article) => chunks.filter((chunk) => chunk.dominio === dominio
      && chunk.kind === "articulo"
      && (!explicitlyRequestedNorms.length ? articleMatches(chunk, article)
        : explicitlyRequestedNorms.some((norm) => chunkMatchesNormativeArticle(chunk, norm, article)))));
    const optionOnlyChunks = Array.from(new Map(optionChunks.filter((chunk) => !mainChunks.some((main) => main.id === chunk.id))
      .map((chunk) => [chunk.id, chunk])).values());
    return [...mainChunks, ...optionOnlyChunks.slice(0, Math.max(0, maxResults - mainChunks.length))];
  };

  if (explicitlyRequestedNorms.length && /\b(?:modifica|modifico|reemplaza|reemplazo|sustituye|sustituyo)\b/.test(normalizeText(input.pregunta))) {
    const amendmentChunks = chunks.filter((chunk) => chunk.kind === "articulo" && explicitlyRequestedNorms.some((norm) => chunkNormativeReferenceRole({
      sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
      jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
    }, norm) === "modifier") && chunk.metadata?.norma_modificatoria);
    if (amendmentChunks.length) return withOptionArticleChunks(amendmentChunks);
  }

  if (explicitlyRequestedNorms.length && requestedArticles.length) {
    const modifierArticleChunks = explicitlyRequestedNorms.flatMap((norm) => requestedArticles.flatMap((article) =>
      chunks.filter((chunk) => chunk.kind === "articulo" && chunkMatchesNormativeArticle(chunk, norm, article)
        && chunkNormativeReferenceRole({ sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
          jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text }, norm) === "modifier")));
    if (modifierArticleChunks.length) return withOptionArticleChunks(modifierArticleChunks);
  }

  if (dominio === "licencias" && isSimplePaternityAnswerQuery(input.pregunta)) {
    const paternityChunks = chunks.filter((chunk) => chunk.dominio === "licencias" && chunk.kind === "articulo"
      && /paternidad|nacimiento de hijo/i.test(String(chunk.metadata?.titulo_articulo || chunk.titulo || ""))
      && explicitlyRequestedNorms.every((norm) => {
        const role = chunkNormativeReferenceRole({ sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia,
          norm: chunk.norma || chunk.referencia, jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text }, norm);
        return role === "original" || role === "unspecified";
      }));
    if (paternityChunks.length) return withOptionArticleChunks(paternityChunks);
  }

  const paternityAdoptionComparison = /\b(?:compar|diferencias?|entre|versus|vs)\w*/.test(normalizeText(input.pregunta))
    && /paternidad/.test(normalizeText(input.pregunta)) && /adopcion|guarda con fines/.test(normalizeText(input.pregunta));
  if (dominio === "licencias" && paternityAdoptionComparison) {
    const comparativeChunks = chunks.filter((chunk) => chunk.dominio === "licencias" && chunk.kind === "articulo"
      && /paternidad|nacimiento de hijo|guarda con fines adoptivos|adopcion/i.test(String(chunk.metadata?.titulo_articulo || chunk.titulo || "")));
    if (comparativeChunks.length) return withOptionArticleChunks(comparativeChunks);
  }

  if (dominio === "licencias" && explicitlyRequestedNorms.length === 0) {
    if (requestedArticles.length > 1) {
      const allRequestedArticles = requestedArticles.flatMap((article) =>
        chunks.filter((chunk) => chunk.dominio === dominio && chunk.kind === "articulo" && articleMatches(chunk, article)));
      return withOptionArticleChunks(Array.from(new Map(allRequestedArticles.map((chunk) => [chunk.id, chunk])).values()));
    }
    if (asksReasonsAndAffairs) {
      return withOptionArticleChunks(["45", "52"].flatMap((article) => chunks.filter((chunk) => chunk.dominio === dominio && chunk.kind === "articulo" && articleMatches(chunk, article))));
    }
  }

  if (dominio === "licencias" && explicitlyRequestedNorms.length === 0 && requestedArticles.length <= 1) {
    const targetArticle = getSpecificLicenseArticle(input.pregunta);
    if (targetArticle && ["20", "21", "22", "30", "35", "40", "45", "49", "52", "55"].includes(targetArticle)) {
      const targetChunks = chunks.filter((chunk) => chunk.dominio === dominio && chunk.kind === "articulo" && articleMatches(chunk, targetArticle));
      if (targetChunks.length) return withOptionArticleChunks(targetChunks);
    }
  }

  if (explicitlyRequestedNorms.length > 1 && articleAssociations.length) {
    const associationsByNorm = new Map(explicitlyRequestedNorms.map((norm) => [normativeIdentityKey(norm),
      articleAssociations.filter((pair) => normativeIdentityKey(pair.norm) === normativeIdentityKey(norm)).map((pair) => pair.article)]));
    if (Array.from(associationsByNorm.values()).every((articles) => articles.length > 0)) {
      const requestedPairs = explicitlyRequestedNorms.flatMap((norm) => (associationsByNorm.get(normativeIdentityKey(norm)) || [])
        .map((article) => ({ norm, article })));
      const pairScopedChunks = requestedPairs.flatMap(({ norm, article }) => chunks.filter((chunk) => chunk.kind === "articulo"
        && chunkMatchesNormativeArticle(chunk, norm, article)));
      return withOptionArticleChunks(Array.from(new Map(pairScopedChunks.map((chunk) => [chunk.id, chunk])).values()));
    }
  }

  if (explicitlyRequestedNorms.length && requestedArticles.length > 1 && articleAssociations.length) {
    const pairScopedChunks = articleAssociations.flatMap(({ norm, article }) => chunks.filter((chunk) => chunk.kind === "articulo"
      && chunkMatchesNormativeArticle(chunk, norm, article)));
    return withOptionArticleChunks(Array.from(new Map(pairScopedChunks.map((chunk) => [chunk.id, chunk])).values()));
  }

  const isMultiNormComparison = /\b(?:comparar|comparacion|compara|comparan|comparando|comparado|diferencias?|relacion|entre|versus|vs)\b/i.test(normalizeText(input.pregunta)) && explicitlyRequestedNorms.length > 1;
  if (isMultiNormComparison) {
    const perNorm = Math.max(1, Math.floor(maxResults / explicitlyRequestedNorms.length));
    const selected: LocalChunk[] = [];
    for (const requestedNorm of explicitlyRequestedNorms) {
      const matches = chunks.filter((chunk) => chunkMatchesNormativeReference({
        sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
        jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
      }, requestedNorm)).map((chunk) => ({ chunk, score: scoreChunk(chunk, input.pregunta, chunk.dominio, contrastText) }))
        .map((match) => {
          const normalizedQuestion = normalizeText(input.pregunta);
          const normalizedText = normalizeText(match.chunk.text);
          const asksSecondaryTechnical = /secundaria/.test(normalizedQuestion) && /tecnica/.test(normalizedQuestion);
          const directlyAddressesSecondaryTechnical = /secundaria|nivel medio/.test(normalizedText) && /tecnic/.test(normalizedText);
          return { ...match, score: match.score + (asksSecondaryTechnical && directlyAddressesSecondaryTechnical ? 120 : 0) };
        })
        .sort((a, b) => b.score - a.score);
      selected.push(...matches.slice(0, perNorm).map(({ chunk }) => chunk));
    }
    return withOptionArticleChunks(selected);
  }

  if (requestedArticles.length > 1) {
    const normScopedChunks = explicitlyRequestedNorms.length
      ? chunks.filter((chunk) => explicitlyRequestedNorms.some((norm) => chunkMatchesNormativeReference({
        sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
        jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
      }, norm)))
      : chunks.filter((chunk) => chunk.dominio === dominio);
    const scopedArticles = requestedArticles.flatMap((article) => normScopedChunks
      .filter((chunk) => chunk.kind === "articulo" && (!explicitlyRequestedNorms.length
        ? articleMatches(chunk, article)
        : explicitlyRequestedNorms.some((norm) => chunkMatchesNormativeArticle(chunk, norm, article))))
      .map((chunk) => [chunk.id, chunk] as const));
    return withOptionArticleChunks(Array.from(new Map(scopedArticles).values()));
  }

  const decreeAndModification = input.pregunta.match(/\b(?:decreto(?:\s+acuerdo)?|dcto\.?\s*acdo\.?)\s*(?:n(?:ro)?[º°.]?\s*)?(\d{2,5})\s*\/\s*(\d{4})/i);
  const resolutionModification = input.pregunta.match(/\bRESRH[- ]?(\d{4})[- ]?(\d+)/i);
  if (decreeAndModification && resolutionModification && /modific|reemplaz/i.test(input.pregunta)) {
    const requestedDecree = parseNormativeReferences(decreeAndModification[0])[0];
    const resolutionNumber = `resrh ${resolutionModification[1]} ${resolutionModification[2]}`;
    const decreeChunks = chunks.filter((chunk) => {
      return Boolean(requestedDecree && chunkMatchesNormativeReference({ sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia, jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text }, requestedDecree));
    });
    const modifyingChunks = chunks.filter((chunk) => {
      const matchesResolution = (value: string) => Array.from(value.matchAll(/\bRESRH[- ]?(\d{4})[- ]?(\d+)(?:-[A-Z0-9]+)*\b/gi))
        .some((match) => `${match[1]} ${match[2]}` === resolutionNumber.replace(/^resrh\s*/i, ""));
      return matchesResolution(`${chunk.norma || ""} ${chunk.metadata?.documento || ""} ${chunk.referencia} ${chunk.text}`);
    });
    const annexChunk = decreeChunks.find((chunk) => /articulo\s*2\b/.test(normalizeText(String(chunk.articulo || ""))) || /como anexo ii/.test(normalizeText(chunk.text)));
    const selected = [annexChunk, ...modifyingChunks.filter((chunk) => /anexo ii|modificacion y reemplazo/i.test(`${chunk.titulo || ""} ${chunk.text}`))]
      .filter((chunk): chunk is LocalChunk => Boolean(chunk));
    if (selected.length) return withOptionArticleChunks(selected);
  }

  if (dominio === "servicios") {
    const preferredServiceChunks = collectPreferredServiceChunks(
      chunks,
      input.pregunta,
      maxResults
    );

    if (preferredServiceChunks.length) {
      return withOptionArticleChunks(preferredServiceChunks);
    }
  }

  if (dominio === "licencias" && isClimateQuestion(input.pregunta)) {
    const onlyArticle49 = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["49"],
      maxResults
    );

    if (onlyArticle49.length) {
      return withOptionArticleChunks(onlyArticle49);
    }
  }

  if (dominio === "licencias" && isLongTreatmentQuestion(input.pregunta)) {
    const longTreatmentChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["20", "21", "22"],
      maxResults
    );

    if (longTreatmentChunks.length) {
      return withOptionArticleChunks(longTreatmentChunks);
    }
  }

  if (dominio === "licencias" && isBereavementQuestion(input.pregunta)) {
    const bereavementChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["48"],
      maxResults
    );

    if (bereavementChunks.length) {
      return withOptionArticleChunks(bereavementChunks);
    }
  }

  if (dominio === "licencias" && isFamilyCareQuestion(input.pregunta)) {
    const familyCareChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["30"],
      maxResults
    );

    if (familyCareChunks.length) {
      return withOptionArticleChunks(familyCareChunks);
    }
  }

  if (dominio === "licencias" && isUnjustifiedAbsenceQuestion(input.pregunta)) {
    const absenceChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["85", "86", "80", "84"],
      maxResults
    );

    if (absenceChunks.length) {
      return withOptionArticleChunks(absenceChunks);
    }
  }

  if (dominio === "licencias" && isMaternityQuestion(input.pregunta)) {
    const maternityChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["27"],
      maxResults
    );

    if (maternityChunks.length) {
      return withOptionArticleChunks(maternityChunks);
    }
  }

  if (dominio === "licencias" && isIllnessDuringWorkQuestion(input.pregunta)) {
    const illnessDuringWorkChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["18"],
      maxResults,
    );

    if (illnessDuringWorkChunks.length) {
      return withOptionArticleChunks(illnessDuringWorkChunks);
    }
  }

  if (dominio === "licencias" && isSuperpositionQuestion(input.pregunta)) {
    const superpositionChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["53", "54"],
      maxResults
    );

    if (superpositionChunks.length) {
      return withOptionArticleChunks(superpositionChunks);
    }
  }

  if (dominio === "licencias" && isExamLicenseQuestion(input.pregunta)) {
    const examChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["35", "36"],
      maxResults
    );

    if (examChunks.length) {
      return withOptionArticleChunks(examChunks);
    }
  }

  if (dominio === "licencias" && isBloodDonationQuestion(input.pregunta)) {
    const bloodDonationChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["50"],
      maxResults
    );

    if (bloodDonationChunks.length) {
      return withOptionArticleChunks(bloodDonationChunks);
    }
  }

  if (dominio === "licencias" && isTrainingLicenseQuestion(input.pregunta)) {
    const trainingChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["41", "34"],
      maxResults
    );

    if (trainingChunks.length) {
      return withOptionArticleChunks(trainingChunks);
    }
  }

  const matchedExpansions = getMatchedExpansions(input.pregunta, dominio);
  const preferredArticles = Array.from(
    new Set(matchedExpansions.flatMap((item) => item.preferredArticles || []))
  );

  if (
    dominio === "licencias" &&
    preferredArticles.includes("16") &&
    isShortTreatmentQuestion(input.pregunta)
  ) {
    const shortTreatmentChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["16", "17"],
      maxResults
    );

    if (shortTreatmentChunks.length) {
      return withOptionArticleChunks(shortTreatmentChunks);
    }
  }

  if (dominio === "licencias" && preferredArticles.includes("53")) {
    const superpositionChunks = collectArticleAndSummaryChunks(
      chunks,
      dominio,
      ["53", "54"],
      maxResults
    );

    if (superpositionChunks.length) {
      return withOptionArticleChunks(superpositionChunks);
    }
  }

  const scored = chunks
    .map((chunk) => ({
      chunk,
      score: scoreChunk(chunk, input.pregunta, dominio, contrastText),
    }))
    .filter((item) => item.score > 0)
    .sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;

      if (a.chunk.kind === "articulo" && b.chunk.kind !== "articulo") return -1;
      if (b.chunk.kind === "articulo" && a.chunk.kind !== "articulo") return 1;

      return 0;
    });

  if (!scored.length) return withOptionArticleChunks([]);

  const topScore = scored[0]?.score || 0;
  const hasExpansion = matchedExpansions.length > 0;
  const hasDirectArticle = extractArticleNumbersFromQuery(input.pregunta).length > 0;

  if (topScore < 12 && !hasExpansion && !hasDirectArticle) {
    return withOptionArticleChunks([]);
  }

  const selected: LocalChunk[] = [];

  for (const item of scored) {
    if (selected.length >= maxResults) break;

    const chunk = item.chunk;

    if (chunk.kind === "resumen" && chunk.articleRefs.length) {
      const articleChunks = getArticleChunksByRefs(
        chunks,
        dominio,
        chunk.articleRefs
      );

      for (const articleChunk of articleChunks) {
        if (selected.length >= maxResults) break;
        uniquePushChunk(selected, articleChunk);
      }

      if (selected.length < maxResults) {
        uniquePushChunk(selected, chunk);
      }

      continue;
    }

    uniquePushChunk(selected, chunk);
  }

  if (dominio === "licencias" && preferredArticles.includes("41")) {
    const article34 = chunks.find(
      (chunk) =>
        chunk.dominio === "licencias" &&
        chunk.kind === "articulo" &&
        String(chunk.articulo) === "34"
    );

    if (article34) {
      uniqueInsertChunk(selected, 1, article34);
    }
  }

  if (preferredArticles.length) {
    const preferredSummaries = getResumenChunksByRefs(
      chunks,
      dominio,
      preferredArticles
    );

    for (const summary of preferredSummaries) {
      if (selected.length >= maxResults) break;
      uniquePushChunk(selected, summary);
    }
  }

  return withOptionArticleChunks(selected);
}

function buildContext(chunks: LocalChunk[], question = ""): string {
  const targets = extractNormArticleAssociations(question).length > 0
    ? resolveRequestedNormativeTargets(question, chunks)?.targets || []
    : [];
  const primaryIds = new Set(targets.map(({ chunk }) => chunk.id));
  const orderedChunks = [...chunks].sort((a, b) => Number(primaryIds.has(b.id)) - Number(primaryIds.has(a.id)));
  const primaryContents = targets.map(({ chunk, article }) => extractVerbatimArticleContent(chunk, article) || "").join("\n\n");
  return orderedChunks
    .map((chunk, index) => {
      const structuredRecord = chunk.dominio === "nomenclador" ? getNomenclatorRecord(chunk) : null;
      const targetArticles = targets.filter((target) => target.chunk.id === chunk.id);
      const content = structuredRecord && (structuredRecord.categoria || structuredRecord.titulo_articulo)
        ? renderNomenclatorRecord(chunk, structuredRecord)
        : chunk.kind === "articulo" && targetArticles.length
          ? targetArticles.map(({ article }) => extractVerbatimArticleContent(chunk, article)).filter(Boolean).join("\n\n")
          : chunk.kind === "articulo" ? buildVerbatimArticleAnswer(chunk) : truncateText(chunk.text, 1200);
      const isPrimary = primaryIds.has(chunk.id);
      const referencedByPrimary = !isPrimary && targets.some(({ article }) => {
        const primaryText = primaryContents;
        return extractArticleNumbersFromQuery(primaryText).includes(String(chunk.articulo || ""));
      });
      const parts = [
        `### Fragmento ${index + 1}`,
        targets.length ? (isPrimary ? "Rol: Evidencia normativa principal solicitada" : referencedByPrimary ? "Rol: Evidencia normativa complementaria (referencia interna documentada)" : "Rol: Evidencia complementaria") : "",
        `Archivo: ${chunk.filename}`,
        `Tipo: ${chunk.kind}`,
        `Fuente: ${chunk.referencia}`,
        chunk.norma ? `Norma identificada: ${chunk.norma}` : "",
        targetArticles.length
          ? `Artículo/s: ${chunk.seccion === "Decreto" ? `Decreto Artículo ${targetArticles.map(({ article }) => article).join(", ")}` : targetArticles.map(({ article }) => article).join(", ")}`
          : chunk.articulo ? `Artículo/s: ${chunk.articulo}` : "",
        chunk.seccion ? `Sección: ${chunk.seccion}` : "",
        chunk.nivel ? `Nivel: ${chunk.nivel}` : "",
        chunk.metadata?.jurisdiccion ? `Jurisdicción: ${chunk.metadata.jurisdiccion}` : "",
        chunk.titulo ? `Título: ${chunk.titulo}` : "",
      chunk.metadata ? `Metadatos documentales: ${JSON.stringify(Object.fromEntries(Object.entries(chunk.metadata).filter(([key]) => /vigencia|actualiz|derog|sustit|histor|observ|nota|control|integridad|faltant|repetid|url_texto/i.test(key))))}` : "",
        chunk.descripcion ? `Descripción: ${chunk.descripcion}` : "",
        chunk.otorgante ? `Funcionario otorgante: ${chunk.otorgante}` : "",
        chunk.interviniente
          ? `Funcionario interviniente: ${chunk.interviniente}`
          : "",
        `Contenido:\n${content}`,
      ];

      return parts.filter(Boolean).join("\n");
    })
    .join("\n\n");
}

function projectPromptEvidenceChunks(chunks: LocalChunk[], question: string): LocalChunk[] {
  const targets = extractNormArticleAssociations(question).length
    ? resolveRequestedNormativeTargets(question, chunks)?.targets || []
    : [];
  return chunks.map((chunk) => {
    const targetArticles = targets.filter((target) => target.chunk.id === chunk.id);
    const structured = chunk.dominio === "nomenclador" ? getNomenclatorRecord(chunk) : null;
    let renderedContent: string;
    if (structured && (structured.categoria || structured.titulo_articulo)) {
      renderedContent = renderNomenclatorRecord(chunk, structured);
    } else if (chunk.kind === "articulo" && targetArticles.length) {
      renderedContent = targetArticles.map(({ article }) => extractVerbatimArticleContent(chunk, article) || "").filter(Boolean).join("\n\n");
    } else if (chunk.kind === "articulo") {
      const article = String(chunk.articulo || "").match(/\d+/)?.[0] || "";
      const isolated = article ? extractVerbatimArticleContent(chunk, article) : null;
      renderedContent = isolated || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text;
    } else {
      renderedContent = truncateText(chunk.text, 1200);
    }
    const visibleArticles = Array.from(new Set([
      ...targetArticles.map(({ article }) => article),
      ...(chunk.kind === "articulo" && !targetArticles.length
        ? Array.from(renderedContent.matchAll(/^[\t ]*\[?ART[IÍ]CULO[\t ]*(\d+)(?=\D|$)/gim), (match) => match[1])
        : []),
    ]));
    const originalRaw = chunk.raw && typeof chunk.raw === "object" && !Array.isArray(chunk.raw)
      ? chunk.raw as Record<string, unknown> : {};
    return {
      ...chunk,
      articulo: visibleArticles.length ? visibleArticles.join(", ") : chunk.articulo,
      articleRefs: visibleArticles.length ? visibleArticles : chunk.articleRefs.filter((article) => renderedContent.includes(String(article))),
      text: renderedContent,
      raw: { ...originalRaw, contenido: renderedContent },
    };
  });
}

function buildLocalNormativeComparisonFallback(chunks: LocalChunk[]): string {
  const provisions = chunks.map((chunk) => {
    const metadata = chunk.metadata || {};
    const originalNorm = String(metadata.documento || chunk.norma || chunk.referencia || "norma documentada");
    const modifier = metadata.norma_modificatoria
      ? `, modificado por el artículo ${metadata.articulo_modificatorio || ""} del ${metadata.norma_modificatoria}`
      : "";
    const content = buildVerbatimArticleAnswer(chunk);
    const extractNotice = (chunk.raw as any)?.transcripcion_literal === false
      ? "Fuente: extracto documental; no es una transcripción literal completa."
      : "";
    const scope = String(metadata.ambito_aplicacion || "").trim();
    return `Artículo ${chunk.articulo} del ${originalNorm}${modifier}.\n\n${content}${extractNotice ? `\n\n${extractNotice}` : ""}${scope ? `\n\nAlcance documentado: ${scope}` : ""}`;
  });
  return `No pude validar la respuesta generada; presento los fragmentos documentales verificados para comparar, sin completar información faltante:\n\n${provisions.join("\n\n---\n\n")}`;
}

function buildLocalFallbackAnswer(
  chunks: LocalChunk[],
  pregunta: string,
): string {
  if (!chunks.length) return NO_ENCONTRADO;

  const requestedNorms = Array.from(new Map(parseNormativeReferences(pregunta).map((norm) => [normativeIdentityKey(norm), norm])).values());
  if (requestedNorms.length) {
    const associations = extractNormArticleAssociations(pregunta);
    const relevant = chunks.filter((chunk) => requestedNorms.some((norm) => chunkMatchesNormativeReference({
      sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
      jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
    }, norm)));
    if (!relevant.length) return `No hay fragmentos documentales identificables de ${requestedNorms.map((norm) => `${norm.kind} ${norm.number}${norm.year ? `/${norm.year}` : ""}`).join(" ni ")} para respaldar esta respuesta. No se sustituirá por información de otra temática.`;
    if (requestedNorms.length > 1 && associations.length) {
      const paired = relevant.filter((chunk) => associations.some((pair) => chunkMatchesNormativeArticle(chunk, pair.norm, pair.article)));
      if (paired.length > 1 && /\b(?:compara|comparar|comparaci[oó]n|diferencias?|entre|versus|vs)\b/i.test(normalizeText(pregunta))) {
        return buildLocalNormativeComparisonFallback(Array.from(new Map(paired.map((chunk) => [chunk.id, chunk])).values()));
      }
      if (paired.length) return buildLocalFallbackAnswer(paired, "");
    }
    if (relevant.length !== chunks.length) return buildLocalFallbackAnswer(relevant, pregunta);
  }

  const requestedArticles = extractArticleNumbersFromQuery(pregunta);
  const multiNormOrArticleQuery = parseNormativeReferences(pregunta).length > 1 || requestedArticles.length > 1;
  const directArticle = requestedArticles.length === 1
    ? chunks.find((chunk) => chunk.kind === "articulo" && articleMatches(chunk, requestedArticles[0]))
    : undefined;
  if (!multiNormOrArticleQuery && directArticle) return buildVerbatimArticleAnswer(directArticle);
  if (!multiNormOrArticleQuery && chunks[0]?.kind === "articulo" && scoreChunk(chunks[0], pregunta, chunks[0].dominio) >= 20) {
    return buildVerbatimArticleAnswer(chunks[0]);
  }

  if (chunks[0]?.dominio === "servicios") {
    const primary = chunks[0];
    const sugerida = getObjectField(primary.raw, ["respuesta_sugerida"]);
    const titulo =
      primary.titulo ||
      getObjectField(primary.raw, ["categoria", "titulo", "nombre"]) ||
      "Servicio SiDCa";

    return [
      `Encontré información relacionada con ${titulo}.`,
      sugerida
        ? truncateText(sugerida, 500)
        : "La documentación disponible contiene información relacionada, pero no detalla una orientación adicional.",
      "La información de respaldo queda disponible en la tarjeta documental.",
    ].join("\n\n");
  }

  const primary = chunks[0];
  const title = primary.articulo
    ? `Artículo ${primary.articulo}${
        primary.descripcion ? ` – ${primary.descripcion}` : ""
      }`
    : primary.descripcion || primary.titulo || "fragmento relacionado";
  const asksForProcedure = /\b(c[oó]mo|qu[eé] tengo que|d[oó]nde|qui[eé]n|cu[aá]ntos?|presentar|tr[aá]mite|procedimiento)\b/i.test(
    pregunta,
  );
  const hasProcedureSignals = /\b(presentar|presentaci[oó]n|solicitud|tr[aá]mite|plazo|deber[aá]|ante)\b/i.test(
    primary.text,
  );

  return [
    `Encontré información relacionada con ${title}.`,
    asksForProcedure && !hasProcedureSignals
      ? "La documentación disponible permite identificar el encuadre normativo, pero no detalla en este fragmento el procedimiento que debés realizar. Para recibir orientación sobre el trámite, comunicate con SiDCa."
      : asksForProcedure
        ? "La documentación disponible contiene indicaciones relacionadas. Podés abrir el artículo para revisar el texto completo antes de realizar el trámite."
      : "La documentación disponible identifica el artículo relacionado. Podés abrirlo para consultar el texto completo.",
    `Base normativa: ${title}.`,
  ].join("\n\n");
}

function extractVerbatimArticleContent(chunk: LocalChunk, requestedArticle: string): string | null {
  const content = getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]);
  if (!content?.trim()) return null;
  const headings = Array.from(content.matchAll(/^[\t ]*\[?ART[IÍ]CULO[\t ]*(\d+)(?=\D|$)[^\n]*/gim));
  let isolated = content;
  if (headings.length) {
    const firstHeadingIndex = headings.findIndex((heading) => heading[1] === requestedArticle);
    if (firstHeadingIndex < 0) return null;
    const firstHeading = headings[firstHeadingIndex];
    const nextHeading = headings.slice(firstHeadingIndex + 1).find((heading) => heading[1] !== requestedArticle);
    const startIndex = firstHeading.index ?? 0;
    const endIndex = nextHeading?.index ?? content.length;
    isolated = content.slice(startIndex, endIndex).trim();
  } else {
    const declaredArticles = new Set((chunk.articleRefs || []).map((article) => String(article).match(/\d+/)?.[0]).filter(Boolean));
    if (!declaredArticles.has(requestedArticle) || declaredArticles.size !== 1) return null;
  }
  const trailingLines = isolated.split(/\r?\n/);
  const finalLine = trailingLines.at(-1)?.trim() || "";
  const separatorBeforeFinal = trailingLines.length > 1 && /^_{5,}$/.test(trailingLines.at(-2)?.trim() || "");
  const normalizedFinal = normalizeText(finalLine);
  const nextSectionHeading = separatorBeforeFinal
    || normalizedFinal === "superposicion de horarios"
    || (requestedArticle === "45" && normalizedFinal === "para acompanar al conyuge concubino");
  if (finalLine && nextSectionHeading) {
    trailingLines.splice(separatorBeforeFinal ? -2 : -1);
    isolated = trailingLines.join("\n").trimEnd();
  }
  return isolated.trim() || null;
}

function buildVerbatimArticleAnswer(chunk: LocalChunk, requestedArticle = String(chunk.articulo || "").match(/\d+/)?.[0] || ""): string {
  let content = extractVerbatimArticleContent(chunk, requestedArticle);
  if (!content) content = getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text;
  const trailingLines = content.split(/\r?\n/);
  const finalLine = trailingLines.at(-1)?.trim() || "";
  const separatorBeforeFinal = trailingLines.length > 1 && /^_{5,}$/.test(trailingLines.at(-2)?.trim() || "");
  const knownArticle45NextSectionHeader = requestedArticle === "45" && normalizeText(finalLine) === "para acompanar al conyuge concubino";
  if (finalLine && (separatorBeforeFinal || normalizeText(finalLine) === "superposicion de horarios" || knownArticle45NextSectionHeader)) {
    trailingLines.splice(separatorBeforeFinal ? -2 : -1);
    content = trailingLines.join("\n").trimEnd();
  }
  return `${chunk.referencia}\n\n${content}`.trim();
}

function localChunkNormativeRole(chunk: LocalChunk, norm: ReturnType<typeof parseNormativeReferences>[number]) {
  return chunkNormativeReferenceRole({ sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia,
    norm: chunk.norma || chunk.referencia, jurisdiction: String(chunk.metadata?.jurisdiccion || ""),
    metadata: chunk.metadata, text: chunk.text }, norm);
}

function primaryNormativeIdentity(chunk: LocalChunk): ReturnType<typeof parseNormativeReferences>[number] | null {
  const identities = [chunk.metadata?.documento, chunk.metadata?.documento_normativo, chunk.metadata?.norma_original,
    chunk.norma, chunk.referencia].filter((value): value is string => typeof value === "string" && Boolean(value));
  const parsed = identities.flatMap((identity) => parseNormativeReferences(identity));
  const originals = parsed.filter((norm) => localChunkNormativeRole(chunk, norm) === "original");
  const unspecified = parsed.filter((norm) => localChunkNormativeRole(chunk, norm) === "unspecified");
  const selected = originals.find((norm) => norm.jurisdiction) || originals[0]
    || unspecified.find((norm) => norm.jurisdiction) || unspecified[0] || null;
  const metadataJurisdiction = String(chunk.metadata?.jurisdiccion || "").trim();
  return selected && !selected.jurisdiction && metadataJurisdiction
    ? { ...selected, jurisdiction: normalizeText(metadataJurisdiction) }
    : selected;
}

function exactArticleControlNotice(chunk: LocalChunk, article: string): { tipo: string; respuesta: string } | null {
  const metadata = chunk.metadata || {};
  const control = metadata.control_documental && typeof metadata.control_documental === "object"
    ? metadata.control_documental as Record<string, unknown> : {};
  const controlText = normalizeText(String(control.contenido || control.observaciones || ""));
  const missingArticles = Array.isArray(control.articulos_faltantes) ? control.articulos_faltantes.map((value) => String(value).replace(/\D/g, "")) : [];
  const sourceLabel = `${chunk.norma || chunk.referencia} artículo ${article}`;
  if (missingArticles.includes(article)) return { tipo: "sin_resultados", respuesta: `${sourceLabel}: el control de integridad documental indica que el artículo no está disponible. No voy a completar ni reconstruir su texto por inferencia.` };
  const targetPattern = new RegExp(`\\bart(?:i|í)culo\\s*${article}(?!\\d)`);
  if (targetPattern.test(controlText) && /truncad|incomplet|fragment/.test(controlText)) {
    return { tipo: "sin_resultados", respuesta: `${sourceLabel}: el control documental advierte que el texto está truncado o incompleto. No puedo reconstruir el contenido faltante ni presentarlo como íntegro.` };
  }
  const update = metadata.actualizacion && typeof metadata.actualizacion === "object"
    ? metadata.actualizacion as Record<string, unknown> : {};
  const status = normalizeText(String(update.estado || metadata.estado_vigencia || ""));
  if (/derogad|sustituid|historico|historica|no citar como texto vigente/.test(status)) {
    const norma = String(update.norma || "").trim();
    const summary = String(update.resumen_no_literal || "").trim();
    return { tipo: "sin_resultados", respuesta: `El artículo solicitado se conserva como texto histórico y figura como ${status}. No corresponde transcribirlo como norma vigente.${norma ? ` La fuente atribuye la actualización a ${norma}.` : ""}${summary ? ` La fuente ofrece un resumen de actualización, no una transcripción oficial: ${summary}` : ""}` };
  }
  return null;
}

function exactArticleStatusWarning(chunk: LocalChunk): string {
  const status = String(chunk.metadata?.estado_vigencia || "").trim();
  if (!status || !/(?:no verificada|no cotejad|no se verific|vigencia.*pendiente)/i.test(status)) return "";
  return `Advertencia documental de vigencia: ${status}`;
}

type ExactArticleResolution = { tipo: string; respuesta: string; chunks: LocalChunk[] };

function resolveDirectNormativeTextRequest(question: string, domain: DominioBackend, chunks: LocalChunk[], parsed?: ParsedQuestion): ExactArticleResolution | null {
  const articles = extractArticleNumbersFromQuery(question);
  if (!isDirectNormativeTextRequest(question, parsed) || articles.length !== 1) return null;
  const article = articles[0];
  const requestedNorms = Array.from(new Map(parseNormativeReferences(question).map((norm) => [normativeIdentityKey(norm), norm])).values());
  const primaryRequestedNorms = requestedNorms.filter((norm) => !isNormReferencedAsModifier(question, norm));
  const isPrimaryChunk = (chunk: LocalChunk) => chunk.kind === "articulo" && !chunk.metadata?.norma_modificatoria && articleMatches(chunk, article)
    && (primaryRequestedNorms.length
      ? primaryRequestedNorms.some((norm) => chunkMatchesNormativeArticle(chunk, norm, article)
        && ["original", "unspecified"].includes(String(localChunkNormativeRole(chunk, norm))))
      : chunk.dominio === domain || domain === "general" || String(chunk.metadata?.dominio || "") === domain);
  const candidates = chunks.filter(isPrimaryChunk);
  if (!candidates.length) {
    return null;
  }

  const identities = new Map<string, LocalChunk[]>();
  for (const chunk of candidates) {
    const norm = primaryNormativeIdentity(chunk);
    const key = norm ? normativeIdentityKey(norm) : `${chunk.sourceId || chunk.filename}|${chunk.referencia}`;
    identities.set(key, [...(identities.get(key) || []), chunk]);
  }
  if (identities.size > 1) {
    const alternatives = Array.from(identities.values()).map((group) => {
      const norm = primaryNormativeIdentity(group[0]);
      const jurisdiction = String(group[0].metadata?.jurisdiccion || norm?.jurisdiction || "").trim();
      return norm ? (jurisdiction
        ? `${jurisdiction}: ${norm.kind}${norm.qualifier === "acuerdo" ? " acuerdo" : ""} ${norm.number}${norm.year ? `/${norm.year}` : ""}`
        : group[0].referencia || `${norm.kind}${norm.qualifier === "acuerdo" ? " acuerdo" : ""} ${norm.number}${norm.year ? `/${norm.year}` : ""}`)
        : group[0].referencia;
    });
    return { tipo: "aclaracion", respuesta: `Hay más de una normativa activa con un artículo ${article}. Indicá cuál querés transcribir: ${Array.from(new Set(alternatives)).join("; ")}.`, chunks: [] };
  }
  const sameIdentityCandidates = Array.from(identities.values())[0] || [];
  const contentByChunk = sameIdentityCandidates.map((chunk) => ({ chunk,
    content: getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || "" }));
  const distinctContents = Array.from(new Set(contentByChunk.map(({ content }) => content)));
  if (distinctContents.length > 1) {
    return { tipo: "aclaracion", respuesta: `La fuente activa contiene más de un registro principal diferente para el artículo ${article} de la misma identidad normativa. No seleccionaré una versión arbitrariamente; hace falta precisar el documento o su versión.`, chunks: [] };
  }
  const chunk = sameIdentityCandidates[0];
  const controlNotice = exactArticleControlNotice(chunk, article);
  if (controlNotice) return { ...controlNotice, chunks: [chunk] };
  const raw = chunk.raw && typeof chunk.raw === "object" ? chunk.raw as Record<string, unknown> : {};
  const rawContent = getObjectField(raw, ["contenido", "content", "texto", "text"]) || "";
  if (raw.transcripcion_literal === false || /^\s*(?:\[art[ií]culo[^\]]*\]\s*)?(?:s[ií]ntesis documental|extracto documental)\s*:/i.test(rawContent)) {
    return { tipo: "sin_resultados", respuesta: `La fuente activa del artículo ${article} está marcada como extracto o síntesis y no contiene una transcripción literal completa. No voy a reconstruir el texto faltante.`, chunks: [chunk] };
  }
  const content = extractVerbatimArticleContent(chunk, article);
  if (!content) return { tipo: "sin_resultados", respuesta: `El registro encontrado no permite aislar de forma segura el texto principal del artículo ${article}; no transcribiré artículos agrupados ni encabezados de otras disposiciones como si fueran parte de él.`, chunks: [chunk] };
  const warning = exactArticleStatusWarning(chunk);
  return { tipo: "respuesta_local", respuesta: [`${chunk.referencia}`, content, warning].filter(Boolean).join("\n\n"), chunks: [chunk] };
}

function addDocumentedCrossReferenceChunks(question: string, selected: LocalChunk[], corpus: LocalChunk[]): LocalChunk[] {
  if (!isNormativeInterpretationRequest(question) || !selected.length) return selected;
  const additions: LocalChunk[] = [];
  for (const sourceChunk of selected) {
    if (sourceChunk.kind !== "articulo") continue;
    const sourceNorm = primaryNormativeIdentity(sourceChunk);
    if (!sourceNorm) continue;
    const sourceContent = getObjectField(sourceChunk.raw, ["contenido", "content", "texto", "text"]) || sourceChunk.text;
    const referencedArticles = extractArticleNumbersFromQuery(sourceContent)
      .filter((article) => !articleMatches(sourceChunk, article));
    for (const article of referencedArticles) {
      const independent = corpus.find((candidate) => candidate !== sourceChunk
        && candidate.kind === "articulo"
        && !candidate.metadata?.norma_modificatoria
        && !selected.some((selectedChunk) => selectedChunk.id === candidate.id)
        && articleMatches(candidate, article)
        && Boolean(extractVerbatimArticleContent(candidate, article))
        && chunkMatchesNormativeArticle(candidate, sourceNorm, article)
        && ["original", "unspecified"].includes(String(localChunkNormativeRole(candidate, sourceNorm)))
        && !exactArticleControlNotice(candidate, article)
        && !additions.includes(candidate));
      if (independent) additions.push(independent);
      if (additions.length >= 4) break;
    }
    if (additions.length >= 4) break;
  }
  if (!additions.length) return selected;
  const combined = [...selected, ...additions];
  const configuredMaxTokens = Number(getEnv("GROQ_MAX_TOKENS") || 900);
  const maxTokens = isComplexRetrievalQuery(question) ? Math.min(Math.max(configuredMaxTokens, 1200), 1800) : Math.min(configuredMaxTokens, 600);
  const references = Array.from(new Set(combined.map((chunk) => chunk.referencia)));
  const estimatedInputTokens = Math.ceil((buildGroqSystemPrompt().length + buildContext(combined, question).length
    + question.length + references.join(" | ").length + 400) / 4);
  return estimatedInputTokens + maxTokens <= GROQ_ESTIMATED_TPM_BUDGET ? combined : selected;
}

function buildDocumentedLicenseAuthorityAnswer(question: string, chunks: LocalChunk[]): string | null {
  const text = normalizeText(question);
  const asksAuthority = /\b(?:autoridad|funcionario|otorgante|anexo ii)\b|\bquien\s+(?:otorga|autoriza|es responsable)\b|\bque\s+(?:organismo|funcionario)\b/.test(text);
  if (!asksAuthority) return null;

  const askedArticles = extractArticleNumbersFromQuery(question);
  const topicArticle = askedArticles.length === 1 ? askedArticles[0]
    : /donacion de sangre/.test(text) ? "50"
      : /fenomenos meteorologicos|razones extraordinarias|fuerza mayor|crecida/.test(text) ? "49"
      : /violencia de genero/.test(text) ? "26"
        : /fallecimiento|muerte del padre|padre.*fallec/.test(text) ? "48"
          : /grupo familiar|familiar.*enferm/.test(text) ? "30"
            : null;
  if (!topicArticle) return null;

  const article = chunks.find((chunk) => chunk.dominio === "licencias" && chunk.kind === "articulo" && articleMatches(chunk, topicArticle));
  if (!article) return null;
  const summary = chunks.find((chunk) => chunk.dominio === "licencias" && chunk.kind === "resumen" && articleMatches(chunk, topicArticle));
  const sections = [
    `Texto del artículo ${topicArticle}:\n${buildVerbatimArticleAnswer(article).split("\n\n").slice(1).join("\n\n")}`,
  ];

  if (summary) {
    sections.unshift(`Autoridad otorgante según la tabla documental “${summary.titulo || "Resumen de Licencia"}”: ${summary.otorgante || "no informado"}. Interviniente: ${summary.interviniente || "no informado"}.`);
    if (/anexo ii/.test(text)) {
      sections.push(`La fila consultada figura en “${summary.titulo || "Resumen de Licencia"}” del JSON disponible.`);
    }
  } else {
    sections.push("Información faltante: la tabla “Resumen de Licencia” no contiene una fila del artículo 50 con campos otorgante e interviniente. El texto del artículo 50 indica que debe presentarse el comprobante en el/los establecimiento/s, pero no identifica qué funcionario otorga la justificación. Para documentarlo, hace falta incorporar y validar una fila del artículo 50 en esa tabla con esos campos; no se asigna una autoridad por inferencia.");
  }
  return sections.join("\n\n");
}

type StructuredComparisonRecord = {
  chunk: LocalChunk;
  data: Record<string, unknown>;
  norm: ReturnType<typeof parseNormativeReferences>[number];
};

function structuredNormMatchesReference(value: string, reference: ReturnType<typeof parseNormativeReferences>[number]): boolean {
  const parsed = parseNormativeReferences(value);
  if (parsed.length) return parsed.some((candidate) => normativeIdentityKey(candidate) === normativeIdentityKey(reference));
  const numeric = value.trim().match(/^(\d[\d.]*)\s*\/\s*(\d{2,4})$/);
  return Boolean(numeric && numeric[1].replace(/\./g, "") === reference.number.replace(/\./g, "")
    && (!reference.year || reference.year.slice(-2) === numeric[2].slice(-2)));
}

function structuredNormSupportsReference(actual: ReturnType<typeof parseNormativeReferences>[number], requested: ReturnType<typeof parseNormativeReferences>[number]): boolean {
  return actual.kind === requested.kind && actual.number.replace(/\./g, "") === requested.number.replace(/\./g, "")
    && (!requested.year || actual.year === requested.year)
    && (!requested.qualifier || actual.qualifier === requested.qualifier)
    && (!requested.jurisdiction || normalizeText(actual.jurisdiction || "") === normalizeText(requested.jurisdiction));
}

function isValidStructuredComparisonValue(value: unknown): boolean {
  if (value === null || typeof value === "string" || typeof value === "boolean") return true;
  if (typeof value === "number") return Number.isFinite(value);
  if (Array.isArray(value)) return value.every(isValidStructuredComparisonValue);
  if (typeof value !== "object") return false;
  const object = value as Record<string, unknown>;
  const hasDays = Object.prototype.hasOwnProperty.call(object, "dias");
  const hasAdditionalDays = Object.prototype.hasOwnProperty.call(object, "dias_adicionales");
  if (hasDays || hasAdditionalDays) {
    if (hasDays === hasAdditionalDays) return false;
    const days = object[hasDays ? "dias" : "dias_adicionales"];
    if (typeof days !== "number" || !Number.isFinite(days) || days < 0) return false;
    if (object.unidad !== undefined && (typeof object.unidad !== "string"
      || !["corridos", "habiles", "hábiles", "laborables"].includes(object.unidad.toLowerCase()))) return false;
    if (object.hasta !== undefined && typeof object.hasta !== "boolean") return false;
    if (object.condicion !== undefined && typeof object.condicion !== "string") return false;
    if (hasAdditionalDays && object.hasta === true) return false;
  }
  return Object.values(object).every(isValidStructuredComparisonValue);
}

function normalizeStructuredEvidence(value: string): string {
  return (value || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9.!?;:\n\s]/g, " ").replace(/[ \t]+/g, " ");
}

function structuredEvidenceTermsPresent(value: string, evidence: string): boolean {
  const ignored = new Set(["para", "desde", "hasta", "cada", "tambien", "segun", "cuando", "dentro", "sobre", "caso", "casos", "esta", "este", "entre", "por", "del", "de", "la", "el", "las", "los", "un", "una", "y", "o", "al"]);
  const terms = normalizeText(value).split(/\s+/).filter((term) => term.length > 3 && !ignored.has(term));
  const evidenceTerms = normalizeText(evidence).split(/\s+/);
  return terms.length > 0 && terms.every((term) => evidenceTerms.some((candidate) => {
    if (candidate === term) return true;
    // Permit inflectional endings (e.g. «suman» / «sumarán») without
    // accepting merely related or partially matching normative terms.
    if (candidate.length < 5 || term.length < 5) return false;
    let commonPrefixLength = 0;
    while (commonPrefixLength < candidate.length && commonPrefixLength < term.length
      && candidate[commonPrefixLength] === term[commonPrefixLength]) commonPrefixLength += 1;
    return commonPrefixLength >= 4;
  }));
}

function structuredDurationEvidenceIsSupported(value: Record<string, unknown>, fieldPath: string[], evidence: string,
  siblingValues: Record<string, unknown>): boolean {
  const isAdditional = Object.prototype.hasOwnProperty.call(value, "dias_adicionales");
  const days = Number(value[isAdditional ? "dias_adicionales" : "dias"]);
  const unit = normalizeText(String(value.unidad || ""));
  const normalizedEvidence = normalizeStructuredEvidence(evidence);
  const pattern = new RegExp(`\\b${days}\\b\\s*\\)?\\s*dias?\\b(?:\\s+(corridos|habiles|laborables))?`, "g");
  const mentions = Array.from(normalizedEvidence.matchAll(pattern));
  if (!mentions.length) return false;
  const genericCaseTerms = new Set(["nacimiento", "plazo", "ordinario", "maximo", "posparto", "dias", "adicionales", "licencia"]);
  const caseTerms = (key: string) => normalizeText(key.replace(/[_-]+/g, " ")).split(/\s+/)
    .filter((term) => term.length > 4 && !genericCaseTerms.has(term));
  const fieldKey = fieldPath.at(-1) || "";
  const targetCaseTerms = caseTerms(fieldKey);
  const siblingCaseTerms = Object.entries(siblingValues)
    .filter(([key, sibling]) => key !== fieldKey && sibling && typeof sibling === "object" && !Array.isArray(sibling)
      && (Object.prototype.hasOwnProperty.call(sibling, "dias") || Object.prototype.hasOwnProperty.call(sibling, "dias_adicionales")))
    .flatMap(([key]) => caseTerms(key));
  const hasAdditionalCue = /\b(?:adicion|amplia|sum|agrega|increment|por cada)\w*/;
  const hasUpperBoundCue = /\b(?:hasta|exceder|maximo)\b/;
  const compatibleMention = mentions.find((mention) => {
    const actualUnit = normalizeText(mention[1] || "");
    const start = mention.index || 0;
    const clauseStart = Math.max(normalizedEvidence.lastIndexOf(".", start), normalizedEvidence.lastIndexOf(";", start), normalizedEvidence.lastIndexOf("!", start), normalizedEvidence.lastIndexOf("?", start), normalizedEvidence.lastIndexOf("\n", start)) + 1;
    const afterNumber = start + mention[0].length;
    const delimiters = [".", ";", "!", "?", "\n"].map((separator) => normalizedEvidence.indexOf(separator, afterNumber)).filter((index) => index >= 0);
    const clauseEnd = delimiters.length ? Math.min(...delimiters) : normalizedEvidence.length;
    const clause = normalizedEvidence.slice(clauseStart, clauseEnd);
    const beforeNumber = normalizedEvidence.slice(clauseStart, start + mention[0].length);
    const unitBlockStart = Math.max(normalizedEvidence.lastIndexOf(";", start), normalizedEvidence.lastIndexOf("\n", start)) + 1;
    const unitBlockDelimiters = [";", "\n"].map((separator) => normalizedEvidence.indexOf(separator, afterNumber)).filter((index) => index >= 0);
    const unitBlockEnd = unitBlockDelimiters.length ? Math.min(...unitBlockDelimiters) : normalizedEvidence.length;
    const contextualUnits = Array.from(new Set(Array.from(normalizedEvidence.slice(unitBlockStart, unitBlockEnd).matchAll(/\b(corridos|habiles|laborables)\b/g), (match) => match[1])));
    const contextualUnit = contextualUnits.length === 1 ? contextualUnits[0] : "";
    if (unit && (actualUnit || contextualUnit) !== unit) return false;
    const clauseTerms = new Set(clause.match(/[a-z0-9]+/g) || []);
    if (targetCaseTerms.length && !targetCaseTerms.every((term) => clauseTerms.has(term))) return false;
    if (!targetCaseTerms.length && siblingCaseTerms.some((term) => clauseTerms.has(term))) return false;
    const hasAdditional = hasAdditionalCue.test(clause);
    if (isAdditional !== hasAdditional) return false;
    if (fieldPath.includes("nacimiento_multiple") && !isAdditional && hasAdditional) return false;
    if (value.hasta === true && !hasUpperBoundCue.test(beforeNumber)) return false;
    if (value.hasta === false && hasUpperBoundCue.test(beforeNumber)) return false;
    return true;
  });
  return Boolean(compatibleMention);
}

function structuredDocumentEvidenceIsSupported(chunk: LocalChunk, data: Record<string, unknown>): boolean {
  const raw = chunk.raw as Record<string, unknown>;
  const content = String(raw.contenido || "");
  if (!content.trim()) return false;
  const title = String(raw.titulo_articulo || raw.titulo || chunk.titulo || "");
  const evidence = `${content}\n${title}\n${chunk.referencia}`;
  const type = String(data.tipo_licencia || data.tipo || "").replace(/[_-]+/g, " ");
  if (type && !structuredEvidenceTermsPresent(type, evidence)) return false;
  if (typeof data.ambito === "string" && !structuredEvidenceTermsPresent(data.ambito.replace(/[_-]+/g, " "), evidence)) return false;
  if (typeof data.inicio === "string" && !structuredEvidenceTermsPresent(data.inicio, evidence)) return false;
  if (data.documentacion !== undefined) {
    const documents = Array.isArray(data.documentacion) ? data.documentacion : [data.documentacion];
    if (!documents.every((item) => typeof item === "string" && structuredEvidenceTermsPresent(item, evidence))) return false;
  }
  if (data.goce_haberes !== undefined) {
    const normalizedEvidence = normalizeText(evidence);
    if (data.goce_haberes === true && !/goce.{0,24}haberes|haberes.{0,24}goce/.test(normalizedEvidence)) return false;
    if (data.goce_haberes === false && !/sin goce|sin percepcion/.test(normalizedEvidence)) return false;
    if (typeof data.goce_haberes === "string" && !structuredEvidenceTermsPresent(data.goce_haberes, evidence)) return false;
  }
  const applicability = data.aplicabilidad_docente;
  if (applicability && typeof applicability === "object" && !Array.isArray(applicability)) {
    const details = applicability as Record<string, unknown>;
    const institutionalNote = String(raw.nota_institucional || "");
    if (details.confirmacion_institucional === true && !/confirma|confirmacion/i.test(institutionalNote)) return false;
    if (String(details.respaldo_normativo_especifico || "").toLowerCase() === "pendiente"
      && !/respaldo normativo especifico.{0,40}pendiente/i.test(normalizeText(institutionalNote))) return false;
  }

  const inspect = (value: unknown, path: string[] = [], siblingValues: Record<string, unknown> = data): boolean => {
    if (Array.isArray(value)) return value.every((item, index) => inspect(item, [...path, String(index)], siblingValues));
    if (!value || typeof value !== "object") {
      const key = path.at(-1) || "";
      if (key === "condicion" && typeof value === "string") return structuredEvidenceTermsPresent(value, content);
      return true;
    }
    const object = value as Record<string, unknown>;
    const hasDays = Object.prototype.hasOwnProperty.call(object, "dias");
    const hasAdditionalDays = Object.prototype.hasOwnProperty.call(object, "dias_adicionales");
    if ((hasDays || hasAdditionalDays) && !structuredDurationEvidenceIsSupported(object, path, content, siblingValues)) return false;
    if (typeof object.condicion === "string") {
      const condition = normalizeText(object.condicion);
      const conditionIsNegative = /\b(?:no|sin|excepto|salvo)\b/.test(condition);
      const source = normalizeStructuredEvidence(content);
      const conditionTerms = condition.split(/\s+/).filter((term) => term.length > 4 && !["tambien", "cuando", "cada", "casos", "primero"].includes(term));
      const matchingSourceClause = source.split(/[.!?;\n]+/).map((clause) => ({ clause,
        overlap: conditionTerms.filter((term) => clause.includes(term)).length,
      })).sort((left, right) => right.overlap - left.overlap)[0];
      if (matchingSourceClause?.overlap && conditionIsNegative !== /\b(?:no|sin|excepto|salvo)\b/.test(matchingSourceClause.clause)) return false;
    }
    return Object.entries(object).every(([key, item]) => inspect(item, [...path, key], object));
  };
  return inspect(data);
}

function structuredComparisonRecord(chunk: LocalChunk): StructuredComparisonRecord | null {
  if (chunk.kind !== "articulo" || !chunk.raw || typeof chunk.raw !== "object") return null;
  const raw = chunk.raw as Record<string, unknown>;
  const value = raw.datos_estructurados;
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const data = value as Record<string, unknown>;
  const article = String(data.articulo ?? "").trim();
  if (!/^\d+[a-z]?$/i.test(article) || article !== String(chunk.articulo || "").trim()) return null;
  const numericNorm = String(data.norma ?? "").trim().match(/^(\d[\d.]*)\s*\/\s*(\d{2,4})$/);
  const declaredNorms = parseNormativeReferences(String(data.norma || ""));
  const documentNorms = parseNormativeReferences([
    chunk.metadata?.documento,
    chunk.norma,
    chunk.referencia,
  ].filter(Boolean).join(" "));
  const matchingNorms = Array.from(new Map((numericNorm
    ? documentNorms.filter((norm) => norm.number.replace(/\./g, "") === numericNorm[1].replace(/\./g, "")
      && (!norm.year || norm.year.slice(-2) === numericNorm[2].slice(-2)))
    : documentNorms.filter((norm) => declaredNorms.some((declared) => normativeIdentityKey(declared) === normativeIdentityKey(norm))))
    .map((norm) => [normativeIdentityKey(norm), norm])).values());
  if (matchingNorms.length !== 1) return null;
  const norm = matchingNorms[0];
  const identity = { sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
    jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text };
  const role = chunkNormativeReferenceRole(identity, norm);
  if (!chunkMatchesNormativeReference(identity, norm) || (role && role !== "original")) return null;

  const modifier = String(data.norma_modificatoria ?? "").trim();
  const metadataModifier = String(chunk.metadata?.norma_modificatoria ?? "").trim();
  const modifierArticle = String(data.articulo_modificatorio ?? "").trim();
  const metadataModifierArticle = String(chunk.metadata?.articulo_modificatorio ?? "").trim();
  if ((modifier || metadataModifier) && (!modifier || !metadataModifier || modifierArticle !== metadataModifierArticle
    || !parseNormativeReferences(metadataModifier).some((candidate) => structuredNormMatchesReference(modifier, candidate)))) return null;
  if (!isValidStructuredComparisonValue(data) || !structuredDocumentEvidenceIsSupported(chunk, data)) return null;
  return { chunk, data, norm };
}

function stripUnverifiedStructuredDataFromChunks(chunks: LocalChunk[]): LocalChunk[] {
  return chunks.map((chunk) => {
    if (!chunk.raw || typeof chunk.raw !== "object") return chunk;
    const raw = chunk.raw as Record<string, unknown>;
    if (!raw.datos_estructurados || typeof raw.datos_estructurados !== "object" || structuredComparisonRecord(chunk)) return chunk;
    const safeRaw = { ...raw };
    delete safeRaw.datos_estructurados;
    return { ...chunk, text: cleanArticleTextByArticle(chunk.articulo, objectToText(safeRaw)) };
  });
}

function containsUnaccountedComparisonTopic(question: string, chunks: LocalChunk[], selected: StructuredComparisonRecord[]): boolean {
  const excluded = new Set([
    "compara", "comparar", "comparacion", "comparando", "diferencia", "diferencias", "contrasta", "contrastar", "contraste", "versus",
    "licencia", "licencias", "maternidad", "paternidad", "docente", "docentes", "regimen", "ambito", "aplicabilidad",
    "articulo", "articulos", "decreto", "acuerdo", "ley", "provincial", "nacional", "administracion", "publica",
    "para", "desde", "hasta", "cada", "tambien", "segun", "cuando", "dentro", "sobre", "caso", "casos", "esta", "este", "entre", "por", "del", "de", "la", "el", "las", "los", "un", "una", "y", "o", "al", "con", "sin", "que", "cual", "son", "las", "una", "uno", "incluida", "incluido", "incluidas", "incluidos",
  ]);
  const queryTerms = normalizeText(question).split(/\s+/).filter((term) => term.length > 4 && !excluded.has(term));
  const selectedIds = new Set(selected.map((record) => record.chunk.id));
  const coveredByStructuredFields = new Set<string>();
  const collect = (value: unknown) => {
    if (Array.isArray(value)) { value.forEach(collect); return; }
    if (!value || typeof value !== "object") return;
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      normalizeText(key.replace(/[_-]+/g, " ")).split(/\s+/).forEach((term) => coveredByStructuredFields.add(term));
      if (typeof item === "string") normalizeText(item).split(/\s+/).forEach((term) => coveredByStructuredFields.add(term));
      else collect(item);
    }
  };
  selected.forEach((record) => collect(record.data));
  const unselectedText = chunks.filter((chunk) => !selectedIds.has(chunk.id))
    .map((chunk) => normalizeText(String((chunk.raw as any)?.contenido || chunk.text || "")));
  return queryTerms.some((term) => !coveredByStructuredFields.has(term)
    && unselectedText.some((text) => text.split(/\s+/).includes(term)));
}

function structuredTopicTerms(record: StructuredComparisonRecord): string[] {
  const type = String(record.data.tipo_licencia || record.data.tipo || "").replace(/[_-]+/g, " ");
  const title = String(record.chunk.titulo || record.chunk.descripcion || "");
  const generic = new Set(["licencia", "licencias", "por", "del", "de", "la", "el", "docente", "docentes", "provincial", "ordinaria"]);
  return Array.from(new Set(normalizeText(`${type} ${title}`).split(/\s+/).filter((term) => term.length > 3 && !generic.has(term))));
}

function formatStructuredComparisonValue(value: unknown, fieldKey = ""): string {
  if (value === null) return "No especificado en la información documental consultada; no permite concluir que el derecho no exista.";
  if (typeof value === "boolean") return fieldKey === "goce_haberes" ? value ? "Sí, con goce de haberes" : "No, sin goce de haberes" : value ? "Sí" : "No";
  if (typeof value === "string") {
    const normalized = normalizeText(value.replace(/[_-]+/g, " "));
    if (fieldKey === "ambito") {
      if (normalized === "administracion publica provincial") return "Administración Pública Provincial";
      if (normalized === "docente") return "Régimen docente";
    }
    if (fieldKey === "goce_haberes") {
      if (normalized === "integro") return "Sí, íntegro";
      if (normalized === "remunerada") return "Sí, remunerada";
    }
    return value.replace(/[_-]+/g, " ");
  }
  if (typeof value === "number") return String(value);
  if (Array.isArray(value)) return value.map((item) => formatStructuredComparisonValue(item)).join("; ");
  if (!value || typeof value !== "object") return "No especificado";

  const object = value as Record<string, unknown>;
  const unit = String(object.unidad || "").toLowerCase();
  const unitLabel = unit === "corridos" ? "días corridos" : unit === "habiles" || unit === "hábiles" ? "días hábiles" : unit ? `días ${unit}` : "días";
  let summary = "";
  if (typeof object.dias_adicionales === "number") summary = `${object.dias_adicionales} ${unitLabel} adicionales`;
  else if (typeof object.dias === "number") summary = `${object.hasta === true ? "Hasta " : ""}${object.dias} ${unitLabel}`;
  if (summary && !object.dias_adicionales && ["nacimiento_prematuro", "nacimiento_multiple", "nacimiento_debil_congenito"].includes(fieldKey)) {
    summary += " (plazo documentado para este supuesto; no señalado como adicional)";
  }
  const details = Object.entries(object)
    .filter(([key]) => !["dias", "dias_adicionales", "unidad", "hasta"].includes(key))
    .map(([key, item]) => `${structuredComparisonLabel(key)}: ${formatStructuredComparisonValue(item, key)}`);
  if (summary && details.length) return `${summary} (${details.join("; ")})`;
  if (summary) return summary;
  return details.length ? details.join("; ") : "No especificado";
}

function structuredComparisonLabel(key: string): string {
  const labels: Record<string, string> = {
    ambito: "Ámbito",
    plazo_ordinario: "Plazo ordinario",
    inicio: "Inicio",
    maximo_posparto_ordinario: "Máximo posparto ordinario",
    nacimiento_prematuro: "Nacimiento prematuro",
    nacimiento_multiple: "Nacimiento múltiple",
    nacimiento_debil_congenito: "Nacimiento débil congénito",
    defuncion_fetal: "Defunción fetal",
    fallecimiento_hijo: "Fallecimiento del hijo",
    goce_haberes: "Goce de haberes",
    documentacion: "Documentación",
    condicion: "Condición",
    confirmacion_institucional: "Confirmación institucional",
    respaldo_normativo_especifico: "Respaldo normativo específico",
  };
  return labels[key] || key.replace(/_/g, " ").replace(/(^|\s)\S/g, (letter) => letter.toUpperCase());
}

function escapeStructuredMarkdownCell(value: string): string {
  return value.replace(/\r?\n/g, "<br>").replace(/\|/g, "\\|");
}

function structuredRecordHasModifier(record: StructuredComparisonRecord, requested: ReturnType<typeof parseNormativeReferences>[number]): boolean {
  const declaredModifiers = parseNormativeReferences(String(record.chunk.metadata?.norma_modificatoria || ""));
  return declaredModifiers.some((modifier) => structuredNormSupportsReference(modifier, requested));
}

function buildStructuredDocumentComparison(question: string, chunks: LocalChunk[], parsedQuestion: ParsedQuestion): { answer: string; chunks: LocalChunk[] } | null {
  const normalizedQuestion = normalizeText(question);
  if (parsedQuestion.options.length || !/\b(?:compara|comparar|comparacion|comparando|diferencias?|contrasta|contrastar|contraste|versus|vs)\b/.test(normalizedQuestion)) return null;
  if (/\b(?:autoridad|funcionario|otorgante|interviniente|responsable)\b|\bquien\s+(?:otorga|autoriza|interviene)\b/.test(normalizedQuestion)) return null;
  if (/\b(?:exclu\w*|excepto|salvo|sin incluir|no compares?|no consideres?|ninguna de las|tampoco)\b/.test(normalizedQuestion)) return null;
  const candidates = chunks.map(structuredComparisonRecord).filter((record): record is StructuredComparisonRecord => Boolean(record));
  if (candidates.length < 2) return null;

  const associations = extractNormArticleAssociations(question);
  const requestedArticles = extractArticleNumbersFromQuery(question);
  if (requestedArticles.length && requestedArticles.length !== associations.length) return null;
  const requestedNorms = Array.from(new Map(parseNormativeReferences(question).map((norm) => [normativeIdentityKey(norm), norm])).values());
  let selected: StructuredComparisonRecord[] = [];
  if (associations.length >= 2) {
    const originalRecords: StructuredComparisonRecord[] = [];
    const accountedNorms = new Set<string>();
    for (const { norm, article } of associations) {
      const pairRecords = candidates.filter((record) =>
      structuredNormSupportsReference(record.norm, norm)
      && record.chunk.articulo === article
        && chunkMatchesNormativeArticle(record.chunk, norm, article));
      if (pairRecords.length === 1) {
        originalRecords.push(pairRecords[0]);
        accountedNorms.add(normativeIdentityKey(norm));
        continue;
      }
      const validModifierReference = isNormReferencedAsModifier(question, norm)
        && candidates.some((record) => record.data.articulo_modificatorio !== undefined
          && String(record.data.articulo_modificatorio) === article && structuredRecordHasModifier(record, norm));
      if (pairRecords.length || !validModifierReference) return null;
      accountedNorms.add(normativeIdentityKey(norm));
    }
    selected = Array.from(new Map(originalRecords.map((record) => [record.chunk.id, record])).values());
    if (selected.length < 2) return null;
    for (const norm of requestedNorms) {
      const isOriginal = selected.some((record) => structuredNormSupportsReference(record.norm, norm));
      const isDeclaredModifier = isNormReferencedAsModifier(question, norm)
        && selected.some((record) => structuredRecordHasModifier(record, norm));
      if (!isOriginal && !isDeclaredModifier && !accountedNorms.has(normativeIdentityKey(norm))) return null;
    }
  } else {
    if (requestedArticles.length) return null;
    const topical = candidates.map((record) => {
      const terms = structuredTopicTerms(record);
      const matchingTerms = terms.filter((term) => normalizedQuestion.includes(term));
      const firstMention = matchingTerms.reduce((index, term) => Math.min(index, normalizedQuestion.indexOf(term)), Number.MAX_SAFE_INTEGER);
      return { record, firstMention, matchesTopic: matchingTerms.length > 0,
        matchesNorm: !requestedNorms.length || requestedNorms.some((norm) => structuredNormSupportsReference(record.norm, norm)) };
    }).filter((candidate) => candidate.matchesTopic && candidate.matchesNorm)
      .sort((left, right) => left.firstMention - right.firstMention)
      .map((candidate) => candidate.record);
    if (topical.length !== 2) return null;
    selected = topical;
    if (containsUnaccountedComparisonTopic(question, chunks, selected)) return null;
    if (requestedNorms.some((norm) => !selected.some((record) => structuredNormSupportsReference(record.norm, norm)
      || isNormReferencedAsModifier(question, norm) && structuredRecordHasModifier(record, norm)))) return null;
  }

  const selectedTopics = selected.flatMap((record) => structuredTopicTerms(record));
  if (selectedTopics.some((term) => new RegExp(`\\b(?:no|sin)\\s+(?:la\\s+|el\\s+)?${term}\\b`).test(normalizedQuestion))) return null;

  selected = Array.from(new Map(selected.map((record) => [record.chunk.id, record])).values());
  if (selected.length < 2) return null;
  const columns = selected.map((record) => {
    const type = String(record.data.tipo_licencia || record.data.tipo || record.chunk.titulo || "Registro documental");
    const normType = record.norm.kind === "decreto"
      ? `Decreto${record.norm.qualifier === "acuerdo" ? " Acuerdo" : ""}`
      : record.norm.kind === "ley" ? "Ley" : "Resolución";
    const modifier = record.data.norma_modificatoria
      ? `, modificado por el artículo ${String(record.data.articulo_modificatorio || "")} del ${String((record.chunk.raw as any)?.norma_modificatoria || `Decreto ${String(record.data.norma_modificatoria)}`)}`
      : "";
    return `${type} — artículo ${record.data.articulo} del ${normType} Nº ${record.norm.number}/${record.norm.year}${modifier}`;
  });
  const excludedKeys = new Set(["tipo_licencia", "tipo", "articulo", "norma", "norma_modificatoria", "articulo_modificatorio", "fuente_url", "aplicabilidad_docente"]);
  const keys = Array.from(new Set(selected.flatMap((record) => Object.keys(record.data).filter((key) => !excludedKeys.has(key)))));
  const rows = keys.map((key) => `| ${escapeStructuredMarkdownCell(structuredComparisonLabel(key))} | ${selected.map((record) =>
    escapeStructuredMarkdownCell(Object.prototype.hasOwnProperty.call(record.data, key)
      ? formatStructuredComparisonValue(record.data[key], key) : "No informado en este registro")).join(" | ")} |`);
  const safeColumns = columns.map(escapeStructuredMarkdownCell);
  const table = [`| Campo | ${safeColumns.join(" | ")} |`, `| --- | ${safeColumns.map(() => "---").join(" | ")} |`, ...rows].join("\n");
  const scopes = selected.map((record, index) => `- ${columns[index]}: ${String(record.data.ambito || "ámbito no informado")}.`);
  const institutionalNotes = selected.flatMap((record) => {
    const applicability = record.data.aplicabilidad_docente;
    if (!applicability || typeof applicability !== "object") return [];
    const value = applicability as Record<string, unknown>;
    if (value.confirmacion_institucional !== true || String(value.respaldo_normativo_especifico || "").toLowerCase() !== "pendiente") return [];
    const rawNote = String((record.chunk.raw as any)?.nota_institucional || "").trim();
    return [rawNote || "La confirmación institucional no acredita por sí sola el respaldo normativo específico, que permanece pendiente."];
  });
  const links = selected.map((record, index) => {
    const url = String(record.data.fuente_url || (record.chunk.raw as any)?.fuente_url || "").trim();
    const reference = columns[index] || record.chunk.referencia;
    return url ? `- [${reference}](${url})` : `- ${reference}`;
  });
  const extractNotice = selected.some((record) => (record.chunk.raw as any)?.transcripcion_literal === false)
    ? "Los registros marcados como extracto no constituyen transcripciones literales completas."
    : "";
  const answer = ["Comparación documental estructurada:", table,
    "Ámbitos documentados:\n" + scopes.join("\n"),
    ...institutionalNotes.map((note) => `Nota institucional y documental: ${note}`),
    extractNotice,
    `Fuentes documentales:\n${links.join("\n")}`,
  ].filter(Boolean).join("\n\n");
  return { answer, chunks: selected.map((record) => record.chunk) };
}

function buildPaternityAnswer(question: string, chunks: LocalChunk[], parsedQuestion?: ParsedQuestion): { answer: string; chunk: LocalChunk } | null {
  if (!isSimplePaternityAnswerQuery(question)) return null;
  const target = chunks.find((chunk) => chunk.dominio === "licencias" && chunk.kind === "articulo"
    && /paternidad|nacimiento de hijo/i.test(String(chunk.metadata?.titulo_articulo || chunk.titulo || ""))
    && extractArticleNumbersFromQuery(question).every((article) => articleMatches(chunk, article))
    && parseNormativeReferences(question).every((norm) => {
      const role = chunkNormativeReferenceRole({ sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia,
        norm: chunk.norma || chunk.referencia, jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text }, norm);
      return role === "original" || role === "unspecified";
    }));
  if (!target) return null;
  const raw = target.raw && typeof target.raw === "object" ? target.raw as Record<string, any> : {};
  const content = String(raw.contenido || target.text || "");
  const summary = content.match(/S[ií]ntesis documental:\s*([\s\S]*?)(?=\s+Nota documental:|$)/i)?.[1]?.trim();
  const note = content.match(/Nota documental:\s*([\s\S]*?)(?=\s+R[eé]gimen general|$)/i)?.[1]?.trim();
  const scope = String(raw.ambito_aplicacion || "").trim();
  const document = String(raw.documento || target.norma || target.referencia).trim();
  const amendment = String(raw.norma_modificatoria || "").trim();
  const amendmentArticle = raw.articulo_modificatorio ? `, modificado por el artículo ${raw.articulo_modificatorio} del ${amendment}` : amendment ? `, modificado por ${amendment}` : "";
  const extractNotice = raw.transcripcion_literal === false
    ? "Advertencia documental: este registro es un extracto y no constituye una transcripción literal completa."
    : "";
  let answer = [
    `Artículo ${target.articulo} del ${document}${amendmentArticle}.`,
    summary || buildVerbatimArticleAnswer(target),
    extractNotice,
    note ? `Nota documental: ${note}` : "",
    scope ? `Alcance: ${scope}` : "",
  ].filter(Boolean).join("\n\n");
  if (parsedQuestion?.options.length) {
    const principalFact = summary?.split(/[.;]/)[0] || "";
    const optionFacts = getOptionFacts(`Artículo ${target.articulo}. ${principalFact}`, parsedQuestion.options);
    const candidates = parsedQuestion.options.filter((option) => optionContainsFacts(option, optionFacts));
    if (candidates.length === 1) answer = `Opción ${candidates[0].label}) ${answer}`;
  }
  return { answer, chunk: target };
}

function buildNormativeModificationAnswer(question: string, chunks: LocalChunk[]): { answer: string; chunks: LocalChunk[] } | null {
  const requestedNorms = parseNormativeReferences(question);
  const asksModification = /\b(?:que )modifica\b|\bmodificaciones? introduce\b|\bque cambios introduce\b/i.test(normalizeText(question));
  if (!requestedNorms.length) return null;
  const requestedArticles = extractArticleNumbersFromQuery(question);
  const amendments = chunks.filter((chunk) => chunk.kind === "articulo" && chunk.metadata?.norma_modificatoria
    && requestedNorms.some((norm) => chunkNormativeReferenceRole({
      sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
      jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
    }, norm) === "modifier")
    && (!requestedArticles.length || requestedArticles.some((article) => articleMatches(chunk, article, "modifier"))));
  if (!asksModification && !amendments.length) return null;
  if (!amendments.length) return null;
  const ordered = Array.from(new Map(amendments.map((chunk) => [chunk.id, chunk])).values())
    .sort((a, b) => Number(a.metadata?.articulo_modificatorio || 0) - Number(b.metadata?.articulo_modificatorio || 0));
  const groups = new Map<string, LocalChunk[]>();
  for (const chunk of ordered) {
    const modifier = String(chunk.metadata?.norma_modificatoria || "la norma modificatoria");
    groups.set(modifier, [...(groups.get(modifier) || []), chunk]);
  }
  const sections = Array.from(groups, ([modifier, group]) => {
    const clauses = group.map((chunk) => `su artículo ${chunk.metadata?.articulo_modificatorio || ""} modifica el artículo ${chunk.articulo} del ${String(chunk.metadata?.documento || chunk.norma || "la norma de base")}, relativo a ${String(chunk.metadata?.titulo_articulo || chunk.titulo || "la materia indicada en el registro")}`);
    const scopes = Array.from(new Set(group.map((chunk) => String(chunk.metadata?.ambito_aplicacion || "").trim()).filter(Boolean)));
    const scopeText = scopes.map((scope) => `Alcance documental: ${scope}`).join("\n");
    const extractNotice = group.some((chunk) => (chunk.raw as any)?.transcripcion_literal === false)
      ? "Fuente: extracto documental; no es una transcripción literal completa."
      : "";
    if (!asksModification && group.length === 1) return [`El artículo ${group[0].metadata?.articulo_modificatorio} del ${modifier} modifica el artículo ${group[0].articulo} del ${String(group[0].metadata?.documento || group[0].norma)}, relativo a ${String(group[0].metadata?.titulo_articulo || group[0].titulo || "la materia indicada en el registro")}.`, extractNotice, scopeText].filter(Boolean).join("\n\n");
    return [`El ${modifier} dispone las siguientes modificaciones: ${clauses.join("; y ")}.`, extractNotice, scopeText].filter(Boolean).join("\n\n");
  });
  return { answer: sections.join("\n\n"), chunks: ordered };
}

function getOptionFacts(text: string, options: ParsedQuestion["options"]): { articles: string[]; norms: string[]; periods: string[]; authorities: string[] } {
  const normalized = normalizeText(text);
  const articles = extractArticleNumbersFromQuery(text);
  const norms = parseNormativeReferences(text).map(normativeIdentityKey);
  const numberWords: Record<string, string> = { un: "1", uno: "1", una: "1", dos: "2", tres: "3", cuatro: "4", cinco: "5", seis: "6", siete: "7", ocho: "8", nueve: "9", diez: "10", quince: "15", veinte: "20", veinticinco: "25", treinta: "30" };
  const periods = Array.from(normalized.matchAll(/\b(\d+(?:[.,]\d+)?|un[oa]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|quince|veinte|veinticinco|treinta)\s*(dias?|horas?|minutos?|meses?|anos?|semanas?)(?:\s*(habiles?|corridos?|laborables?|semanales?))?\b/g), (match) => {
    const amount = numberWords[match[1]] || match[1].replace(",", ".");
    return `${amount} ${match[2]}${match[3] ? ` ${match[3]}` : ""}`;
  });
  const authorityPatterns = [
    /\bdirector(?:a)?\s+(?:de\s+)?(?:la\s+)?unidad escolar\b/gi,
    /\bdirector(?:a)?\s+(?:de\s+)?nivel\b/gi,
    /\bsecretario(?:a)?\s+(?:de\s+)?(?:la\s+)?unidad escolar\b/gi,
    /\bdireccion provincial de recursos humanos\b/gi,
    /\bdprh\b/gi,
    /\bministerio de educacion(?:, ciencia y tecnologia)?\b/gi,
  ];
  const authorities = authorityPatterns.flatMap((pattern) => Array.from(text.matchAll(pattern), (match) => normalizeText(match[0])));
  const optionAuthorities = options.flatMap((option) => authorityPatterns.flatMap((pattern) => Array.from(option.text.matchAll(pattern), (match) => normalizeText(match[0]))));
  return { articles, norms, periods, authorities: Array.from(new Set([...authorities, ...optionAuthorities.filter((authority) => normalized.includes(authority))]))
    .filter((authority) => normalized.includes(authority)) };
}

function optionContainsFacts(option: ParsedQuestion["options"][number], facts: ReturnType<typeof getOptionFacts>): boolean {
  const optionFacts = getOptionFacts(option.text, []);
  return facts.articles.every((article) => optionFacts.articles.includes(article))
    && facts.norms.every((norm) => optionFacts.norms.includes(norm))
    && facts.periods.every((period) => optionFacts.periods.includes(period))
    && facts.authorities.every((authority) => optionFacts.authorities.includes(authority));
}

function reconcileAnswerOptions(answer: string, question: string, parsed: ParsedQuestion): { answer: string; ambiguous: boolean } {
  if (parsed.options.length < 2) return { answer, ambiguous: false };
  const optionLabelsOnly = parsed.selectionMode === "multiple"
    && /^(?:(?:las? )?(?:opciones? )?(?:correctas? )?(?:son|:)?\s*)?[A-E](?:\s*(?:,|y|e|&)\s*[A-E]){1,4}[.!]?$/i.test(answer.trim());
  if (optionLabelsOnly) return { answer, ambiguous: true };

  let reconciled = answer;
  let ambiguous = false;
  const answerClaim = /(?:^|[\s([{*_`~])([A-E])([).:\-])\s*([^;\r\n.!?]{1,220})/g;
  let match: RegExpExecArray | null;
  const changes: Array<{ start: number; end: number; replacement: string }> = [];
  while ((match = answerClaim.exec(answer)) !== null) {
    const label = match[1];
    const claim = match[3];
    const facts = getOptionFacts(claim, parsed.options);
    if (!facts.articles.length && !facts.norms.length && !facts.periods.length && !facts.authorities.length) continue;
    const labeled = parsed.options.find((option) => option.label === label);
    if (!labeled) continue;
    const candidates = parsed.options.filter((option) => optionContainsFacts(option, facts));
    if (optionContainsFacts(labeled, facts)) {
      if (candidates.length > 1 && ((/\b(?:quien|autoridad|otorga|autoriz|interviniente|otorgante)\b/i.test(normalizeText(question)) && !facts.authorities.length)
        || (/\b(?:cuantos?|cuantas?|dias?|horas?|plazo|duracion)\b/i.test(normalizeText(question)) && !facts.periods.length))) ambiguous = true;
      continue;
    }
    if (candidates.length === 1) {
      const absoluteLabelStart = match.index + match[0].indexOf(label);
      changes.push({ start: absoluteLabelStart, end: absoluteLabelStart + label.length, replacement: candidates[0].label });
    } else {
      ambiguous = true;
    }
  }
  for (const change of changes.sort((a, b) => b.start - a.start)) {
    reconciled = `${reconciled.slice(0, change.start)}${change.replacement}${reconciled.slice(change.end)}`;
  }
  return { answer: reconciled, ambiguous };
}

function buildDocumentedServiceAnswer(chunks: LocalChunk[], pregunta: string): { answer: string; chunk: LocalChunk | null } | null {
  const normalizedQuestion = normalizeText(pregunta);
  const attendanceProofRequest = /\bconstancias?\b/.test(normalizedQuestion) && /\basistencia presencial\b/.test(normalizedQuestion);
  const isCertificateRequest = !attendanceProofRequest && /\bcertificados?\b/.test(normalizedQuestion) && !isMedicalCertificateQuestion(pregunta);
  if (attendanceProofRequest) {
    const sourceChunk = chunks.find((chunk) => getServiceItemId(chunk) === normalizeText("sidca_certificados")) || null;
    return { answer: "La documentación distingue los certificados de capacitación de las constancias de asistencia presencial, pero no describe en esta ficha el procedimiento para solicitar una constancia. No puedo inferirlo a partir del trámite de certificados de cursos.", chunk: sourceChunk };
  }
  if (isApprovedCoursesServiceQuestion(pregunta)) {
    const training = chunks.find((chunk) => getServiceItemId(chunk) === normalizeText("sidca_capacitaciones"));
    if (training) {
      const raw = typeof training.raw === "object" && training.raw !== null
        ? training.raw as Record<string, unknown>
        : {};
      const location = getObjectField(training.raw, ["ubicacion_app"]);
      const options = Array.isArray(raw.opciones_app) ? raw.opciones_app.map((option: unknown) => String(option || "")) : [];
      const approvedOption = options.find((option: string) => normalizeText(option) === "cursos aprobados");
      if (location && approvedOption) {
        const path = location.split(">").map((part) => part.trim()).filter((part) => part && normalizeText(part) !== "home");
        const normalizedPath = path.map(normalizeText);
        if (!normalizedPath.includes(normalizeText(approvedOption))) path.push(approvedOption);
        return { answer: `Podés consultar tus cursos aprobados en ${path.join(" > ")}.`, chunk: training };
      }
      const suggestedTraining = getObjectField(training.raw, ["respuesta_sugerida"]);
      if (suggestedTraining && /cursos? aprobados?/i.test(suggestedTraining)) return { answer: suggestedTraining.trim(), chunk: training };
    }
  }
  const primary = isCertificateRequest
    ? chunks.find((chunk) => getServiceItemId(chunk) === normalizeText("sidca_certificados"))
    : undefined;
  if (isCertificateRequest && !primary) {
    return { answer: "No encontré una ficha documental específica de certificados con instrucciones confirmadas. La información disponible sobre capacitaciones no permite inferir el procedimiento para obtener o descargar un certificado; hace falta actualizar la documentación de certificados antes de orientar el trámite.", chunk: null };
  }
  const service = primary || chunks.find((chunk) => chunk.dominio === "servicios");
  if (!service) return null;
  const suggested = getObjectField(service.raw, ["respuesta_sugerida"]);
  const title = service.titulo || getObjectField(service.raw, ["titulo_articulo", "categoria", "titulo"]) || "el servicio";
  if (!suggested) return { answer: `La documentación identifica ${title}, pero no incluye una respuesta_sugerida con instrucciones suficientes. Hace falta documentar el procedimiento confirmado antes de orientar al usuario.`, chunk: service };
  const asksDownload = /\b(?:descarg|imprim|obten|baj[aá]r?)\w*\b/.test(normalizedQuestion);
  if (isCertificateRequest && asksDownload) {
    const normalizedDocument = normalizeText(`${suggested} ${service.text} ${getObjectField(service.raw, ["contenido", "content"])}`);
    const sourceConfirmsDownloadDisabled = /descarga (?:de )?certificados?[^.]{0,100}no se encuentra habilitada/.test(normalizedDocument)
      || /descarga (?:de )?certificados?[^.]{0,100}no esta habilitada/.test(normalizedDocument)
      || /descarga (?:de )?certificados?[^.]{0,100}no disponible/.test(normalizedDocument);
    if (sourceConfirmsDownloadDisabled) return { answer: suggested.trim(), chunk: service };
    return { answer: `La ficha documental “${title}” indica: ${suggested.trim()}\n\nLa fuente no confirma que la ruta ni el estado de impresión reflejen la versión actual de la APP SIDCA. No puedo confirmar el procedimiento vigente; hace falta actualizar y validar esta ficha antes de orientar la descarga.`, chunk: service };
  }
  return { answer: suggested.trim(), chunk: service };
}

type NomenclatorResolution = { answer: string; chunks: LocalChunk[]; clarification?: boolean };

type NomenclatorCandidate = {
  chunk: LocalChunk;
  record: Record<string, any>;
  category: string;
  identity: string;
  sourceKind: "common" | "centers" | "gardens" | "other";
  roleAnchor: string;
  roleDetails: string[];
  pof: boolean;
  institution: string;
};

function getNomenclatorRecord(chunk: LocalChunk): Record<string, any> | null {
  return chunk.raw && typeof chunk.raw === "object" && !Array.isArray(chunk.raw)
    ? chunk.raw as Record<string, any>
    : null;
}

function nomenclatorRecordIdentity(chunk: LocalChunk, record: Record<string, any>): string {
  return normalizeText(`${chunk.sourceId || ""} ${chunk.filename} ${chunk.referencia} ${record.normativa || ""} ${record.documento || ""} ${record.titulo_documento || ""}`);
}

function isNomenclatorPof(record: Record<string, any>): boolean {
  return /pof|anexo unico\s*[–-]?\s*escuela|planta organica/.test(normalizeText(`${record.tipo || ""} ${record.alcance || ""} ${record.titulo_articulo || ""} ${record.articulo || ""}`));
}

function normalizeCargoLabel(value: string): string {
  return normalizeText(value)
    .replace(/\b(director|vicedirector|maestro|profesor|secretario|prosecretario|preceptor|bibliotecario|supervisor|rector|vicerrector) a\b/g, "$1")
    .replace(/\b(vicedirector|vicerrector)\s+de\b/g, "$1 de");
}

function cargoAnchorAndDetails(value: string): { anchor: string; details: string[] } {
  const normalized = normalizeCargoLabel(value).replace(/\bjornada\b.*$/i, "");
  const tokens = normalized.split(/\s+/).filter(Boolean);
  const ignored = new Set(["cargo", "docente", "nivel", "categoria", "de", "del", "la", "el", "las", "los", "y", "en", "para", "con"]);
  const roleIndex = tokens.findIndex((token) => !ignored.has(token));
  if (roleIndex < 0) return { anchor: "", details: [] };
  const anchor = tokens[roleIndex];
  const detailIgnored = new Set([...ignored, "educacion", "comun", "unidad", "institucional", "jardin", "maternal", "escuela", "inicial", "primario", "primaria", "secundario", "secundaria", "superior", "artistica", "tecnico", "tecnica", "jornada", "completa", "extendida", "simple", "js", "jc"]);
  return { anchor, details: tokens.slice(roleIndex + 1).filter((token) => !detailIgnored.has(token) && token.length > 2) };
}

function nomenclatorSourceKind(identity: string): NomenclatorCandidate["sourceKind"] {
  if (/2453|centros educativos/.test(identity)) return "centers";
  if (/1480|jardines maternales|pasitos cuidados/.test(identity)) return "gardens";
  if (/2431|nomenclador docente/.test(identity)) return "common";
  return "other";
}

function nomenclatorJornada(candidate: NomenclatorCandidate): string {
  const normalized = normalizeText(`${candidate.record.jornada || ""} ${candidate.category}`);
  if (/jornada completa|\bjc\b/.test(normalized)) return "completa";
  if (/jornada extendida/.test(normalized)) return "extendida";
  if (/jornada simple|\bjs\b/.test(normalized)) return "simple";
  return "";
}

function nomenclatorLevel(candidate: NomenclatorCandidate): string {
  return normalizeText(`${candidate.record.nivel_modalidad || ""} ${candidate.record.nivel_educativo || ""} ${candidate.record.nivel || ""} ${candidate.record.modalidad || ""}`);
}

function nomenclatorMatchesLevel(candidate: NomenclatorCandidate, requested: string): boolean {
  const level = nomenclatorLevel(candidate);
  if (level.includes(requested) || /\btodos\b/.test(level)) return true;
  if (requested === "nivel inicial") return /\b(?:inicial|maternal)\b/.test(level);
  return false;
}

function nomenclatorComparisonSegments(question: string, roleAnchors: string[]): string[] {
  const normalized = normalizeCargoLabel(question);
  const explicit = normalized.split(/\s+\b(?:vs\.?|versus|contra)\b\s+/i).map((part) => part.trim()).filter(Boolean);
  if (explicit.length > 1) return explicit;
  const anchors = roleAnchors.sort((left, right) => right.length - left.length).map((value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!anchors.length) return [normalized];
  const anchorPattern = `(?:${anchors.join("|")})`;
  const separator = new RegExp(`\\s+(?:con|y)\\s+(?=(?:(?:un|una|el|la)\\s+)?${anchorPattern}\\b)`, "i");
  return normalized.split(separator).map((part) => part.trim()).filter(Boolean);
}

function getNomenclatorNumber(record: Record<string, any>, keys: string[]): number | null {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && /^\d+(?:\.\d+)?$/.test(value.trim())) return Number(value);
  }
  return null;
}

function renderNomenclatorRecord(chunk: LocalChunk, record: Record<string, any>, includeInternalId = true): string {
  const category = String(record.categoria || record.titulo_articulo || record.titulo || record.nombre || "Cargo sin denominación");
  const norm = String(record.normativa || record.documento || record.fuente || chunk.referencia);
  const normalizedCategory = normalizeText(category);
  const jornada = record.jornada || (normalizedCategory.includes("jornada completa") || /\bjc\b/.test(normalizedCategory) ? "Completa" : normalizedCategory.includes("jornada extendida") ? "Extendida" : normalizedCategory.includes("jornada simple") || /\bjs\b/.test(normalizedCategory) ? "Simple" : "");
  const hours = getNomenclatorNumber(record, ["horas_reloj_semanales"]);
  const chairHours = getNomenclatorNumber(record, ["horas_catedra_semanales", "horas_catedra"]);
  const clockMinutes = getNomenclatorNumber(record, ["minutos_reloj_semanales", "minutos_reloj"]);
  const salary = getNomenclatorNumber(record, ["puntos_salariales", "puntos_nomenclador", "puntaje_salarial", "puntos"]);
  const incompatibility = getNomenclatorNumber(record, ["puntaje_incompatibilidad", "puntos_incompatibilidad", "puntaje_compatibilidad"]);
  const fields = [
    `Cargo: ${category}`,
    record.nivel_modalidad || record.nivel_educativo || record.nivel ? `Nivel/modalidad: ${record.nivel_modalidad || record.nivel_educativo || record.nivel}` : "",
    record.modalidad ? `Modalidad: ${record.modalidad}` : "",
    record.institucion || record.tipo_institucion ? `Institución: ${record.institucion || record.tipo_institucion}` : "",
    jornada ? `Jornada: ${jornada}` : "",
    `Horas reloj semanales: ${hours === null ? "sin dato en el registro" : hours}`,
    chairHours === null ? "" : `Horas cátedra semanales: ${chairHours}`,
    clockMinutes === null ? "" : `Minutos reloj semanales: ${clockMinutes}`,
    `Puntos salariales/nomenclador: ${salary === null ? "sin dato en el registro" : salary}`,
    `Puntos de incompatibilidad: ${incompatibility === null ? "sin dato en el registro" : incompatibility}`,
    `Norma: ${norm}`,
    record.alcance && isNomenclatorPof(record) ? `Alcance: ${record.alcance}` : "",
    includeInternalId && record.id ? `ID documental: ${record.id}` : "",
  ].filter(Boolean);
  return fields.join("\n");
}

function resolveNomenclatorQuery(pregunta: string, chunks: LocalChunk[]): NomenclatorResolution | null {
  const text = normalizeText(pregunta);
  const compare = /\b(?:comparar|comparacion|compara|comparan|comparando|comparado|diferencias?|entre|versus|vs|contra)\b/.test(text);
  const pofAsked = /\bpof\b|planta organica funcional/.test(text);
  const explicitlyRequestedNorms = parseNormativeReferences(pregunta);
  const asksMetrics = /\b(?:horas?|carga horaria|puntos?|puntaje|incompatibilidad|jornada)\b/.test(text);
  const candidates = chunks.flatMap((chunk): NomenclatorCandidate[] => {
    if (chunk.dominio !== "nomenclador") return [];
    const record = getNomenclatorRecord(chunk);
    if (!record) return [];
    const identity = nomenclatorRecordIdentity(chunk, record);
    const category = normalizeText(String(record.categoria || record.titulo_articulo || record.titulo || ""));
    const institution = normalizeText(String(record.institucion || record.establecimiento || record.escuela || record.nombre_institucion || record.unidad_institucional || ""));
    const signature = cargoAnchorAndDetails(category);
    const sourceKind = nomenclatorSourceKind(identity);
    const pof = isNomenclatorPof(record);
    if (!signature.anchor || (pof && !pofAsked) || (!pof && pofAsked)) return [];
    if (explicitlyRequestedNorms.length && !explicitlyRequestedNorms.some((norm) => chunkMatchesNormativeReference({
      sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
      jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
    }, norm))) return [];
    return [{ chunk, record, category, identity, sourceKind, roleAnchor: signature.anchor, roleDetails: signature.details, pof, institution }];
  });
  if (!asksMetrics && !compare || !candidates.length) return null;

  const availableAnchors = Array.from(new Set(candidates.map((candidate) => candidate.roleAnchor)));
  const explicitAnchors = availableAnchors.filter((anchor) => new RegExp(`(?:^|\\s)${anchor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|\\s)`).test(text));
  const candidateDetails = new Set(candidates.flatMap((candidate) => candidate.roleDetails));
  const explicitDetails = Array.from(candidateDetails).filter((detail) => new RegExp(`(?:^|\\s)${detail.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|\\s)`).test(text));
  const requestedJornadas = ["completa", "extendida", "simple"].filter((jornada) =>
    new RegExp(`\\bjornada\\s+${jornada}\\b|\\b${jornada}\\b`).test(text));
  const specificLevels = ["primario comun", "primario especial", "primario adulto", "educacion inicial", "nivel inicial", "educacion tecnica", "nivel secundario"];
  const requestedSpecificLevels = specificLevels.filter((level) => text.includes(level));
  const requestedLevels = requestedSpecificLevels.length ? requestedSpecificLevels : ["inicial", "primaria", "primario", "secundaria", "secundario", "superior"].filter((level) => new RegExp(`\\b${level}\\b`).test(text));
  const requestedInstitutions: NomenclatorCandidate["sourceKind"][] = [];
  if (/centros? educativos?/.test(text)) requestedInstitutions.push("centers");
  if (/jardines? maternales?|pasitos cuidados?/.test(text)) requestedInstitutions.push("gardens");
  if (/escuela comun|escuela primaria|escuela secundaria/.test(text)) requestedInstitutions.push("common");

  const matchesSegment = (candidate: NomenclatorCandidate, segment: string, dimension?: { kind: string; value: string }): boolean => {
    const segmentText = normalizeCargoLabel(segment);
    const segmentAnchors = availableAnchors.filter((anchor) => new RegExp(`(?:^|\\s)${anchor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|\\s)`).test(segmentText));
    if (segmentAnchors.length && !segmentAnchors.includes(candidate.roleAnchor)) return false;
    const abbreviatedCenterDirector = /\bdirector de centros? educativos?\b/.test(segmentText)
      && candidate.roleAnchor === "director" && candidate.sourceKind === "centers";
    const segmentDetails = Array.from(candidateDetails).filter((detail) => !availableAnchors.includes(detail)
      && new RegExp(`(?:^|\\s)${detail.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|\\s)`).test(segmentText));
    const detailsForRole = new Set(candidates.filter((item) => item.roleAnchor === candidate.roleAnchor).flatMap((item) => item.roleDetails));
    if (!abbreviatedCenterDirector && segmentDetails.some((detail) => detailsForRole.has(detail) && !candidate.roleDetails.includes(detail))) return false;
    if (!abbreviatedCenterDirector && candidate.roleDetails.some((detail) => !availableAnchors.includes(detail) && !segmentDetails.includes(detail))) return false;
    const centers = /centros? educativos?/.test(segmentText);
    const gardens = /jardines? maternales?|pasitos cuidados?/.test(segmentText);
    const common = /escuela comun|escuela primaria|escuela secundaria/.test(segmentText);
    if (centers && candidate.sourceKind !== "centers" || gardens && candidate.sourceKind !== "gardens" || common && candidate.sourceKind !== "common") return false;
    const namedInstitutions = Array.from(new Set(candidates.map((item) => item.institution).filter(Boolean)));
    const requestedNamedInstitutions = namedInstitutions.filter((institution) => segmentText.includes(institution));
    if (requestedNamedInstitutions.length && !requestedNamedInstitutions.includes(candidate.institution)) return false;
    const journeyOptions = ["completa", "extendida", "simple"].filter((journey) => new RegExp(`\\bjornada\\s+${journey}\\b|\\b${journey}\\b`).test(segmentText));
    const specificLevelOptions = specificLevels.filter((level) => segmentText.includes(level));
    const levelOptions = specificLevelOptions.length ? specificLevelOptions : ["inicial", "primaria", "primario", "secundaria", "secundario", "superior"].filter((level) => new RegExp(`\\b${level}\\b`).test(segmentText));
    const jornada = nomenclatorJornada(candidate);
    const level = nomenclatorLevel(candidate);
    if (journeyOptions.length && !journeyOptions.includes(jornada)) return false;
    if (levelOptions.length && !levelOptions.some((option) => nomenclatorMatchesLevel(candidate, option))) return false;
    if (dimension?.kind === "role" && candidate.roleAnchor !== dimension.value) return false;
    if (dimension?.kind === "journey" && jornada !== dimension.value) return false;
    if (dimension?.kind === "level" && !nomenclatorMatchesLevel(candidate, dimension.value)) return false;
    if (dimension?.kind === "institution" && candidate.sourceKind !== dimension.value) return false;
    return true;
  };

  const roleAnchors = explicitAnchors.length ? explicitAnchors : availableAnchors.filter((anchor) => new RegExp(`(?:^|\\s)${anchor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:$|\\s)`).test(text));
  let segments = compare ? nomenclatorComparisonSegments(pregunta, roleAnchors) : [pregunta];
  if (compare && segments.length > 1) {
    const segmentTexts = segments.map(normalizeCargoLabel);
    const sharedQualifiers: string[] = [];
    const roleDescriptorSignatures = segmentTexts.map((segment) => {
      const tokens = segment.split(/\s+/);
      const anchorIndex = tokens.findIndex((token) => availableAnchors.includes(token));
      return anchorIndex < 0 ? "" : cargoAnchorAndDetails(tokens.slice(anchorIndex).join(" ")).details.sort().join(" ");
    });
    const sameExplicitCargo = roleAnchors.length === 1 && roleDescriptorSignatures.every((signature) => signature === roleDescriptorSignatures[0]);
    if (requestedSpecificLevels.length === 1 && sameExplicitCargo
      && segmentTexts.filter((segment) => specificLevels.some((level) => segment.includes(level))).length < segments.length) {
      sharedQualifiers.push(requestedSpecificLevels[0]);
    }
    if (sharedQualifiers.length) segments = segments.map((segment) => `${segment} ${sharedQualifiers.join(" ")}`);
  }
  let groups: NomenclatorCandidate[][] = [];
  if (compare && segments.length > 1) {
    groups = segments.map((segment) => candidates.filter((candidate) => matchesSegment(candidate, segment)));
  } else if (compare && requestedJornadas.length > 1) {
    groups = requestedJornadas.map((journey) => candidates.filter((candidate) => matchesSegment(candidate, text, { kind: "journey", value: journey })));
  } else if (compare && roleAnchors.length > 1) {
    groups = roleAnchors.map((role) => candidates.filter((candidate) => matchesSegment(candidate, text, { kind: "role", value: role })));
  } else if (compare && requestedLevels.length > 1) {
    groups = Array.from(new Set(requestedLevels.map((level) => level.replace(/o$/, "a")))).map((level) => candidates.filter((candidate) => matchesSegment(candidate, text, { kind: "level", value: level })));
  } else if (compare && requestedInstitutions.length > 1) {
    groups = requestedInstitutions.map((institution) => candidates.filter((candidate) => matchesSegment(candidate, text, { kind: "institution", value: institution })));
  }

  const uniqueCandidates = (items: NomenclatorCandidate[]) => Array.from(new Map(items.map((item) => [String(item.record.id || item.chunk.id), item])).values());
  const clarificationPrompt = (items: NomenclatorCandidate[]): string => {
    const dimensions = new Set<string>();
    if (new Set(items.map((item) => nomenclatorJornada(item)).filter(Boolean)).size > 1) dimensions.add("jornada");
    if (new Set(items.map((item) => nomenclatorLevel(item)).filter(Boolean)).size > 1) dimensions.add("nivel educativo");
    if (new Set(items.map((item) => item.sourceKind)).size > 1 || new Set(items.map((item) => item.institution).filter(Boolean)).size > 1) dimensions.add("institución");
    if (new Set(items.map((item) => item.category)).size > 1) dimensions.add("denominación exacta del cargo");
    return dimensions.size ? `Precisá ${Array.from(dimensions).join(", ")}.` : "Precisá a qué registro te referís.";
  };
  const alternativeLabel = (item: NomenclatorCandidate): string => {
    const category = String(item.record.categoria || item.record.titulo_articulo || "Cargo");
    const level = String(item.record.nivel_educativo || item.record.nivel_modalidad || item.record.nivel || "");
    return `${category}${level ? ` — ${level}` : ""}${item.pof ? " — POF institucional" : ""}`;
  };
  if (groups.length >= 2) {
    groups = groups.map(uniqueCandidates);
    if (groups.some((group) => group.length !== 1)) {
      const alternatives = uniqueCandidates(groups.flat());
      const options = alternatives.slice(0, 8).map(alternativeLabel);
      const more = alternatives.length > 8 ? ` y ${alternatives.length - 8} alternativas más` : "";
      const missingSegments = segments.filter((_, index) => groups[index].length === 0);
      const clarification = missingSegments.length
        ? `No encontré registros compatibles para ${missingSegments.map((segment) => `«${segment}»`).join(" y ")}. Confirmá el cargo y, si corresponde, la institución o el nivel educativo.`
        : clarificationPrompt(alternatives);
      return { answer: `No pude identificar de manera unívoca cada cargo de la comparación. Alternativas documentadas: ${options.join("; ")}${more}. ${clarification}`, chunks: alternatives.map((item) => item.chunk), clarification: true };
    }
    const selected = groups.map((group) => group[0]);
    const label = (item: NomenclatorCandidate) => String(item.record.categoria || item.record.titulo_articulo || "Cargo");
    const metrics = [
      { label: "Horas reloj semanales", keys: ["horas_reloj_semanales"], unit: "" },
      { label: "Horas cátedra semanales", keys: ["horas_catedra_semanales", "horas_catedra"], unit: "" },
      { label: "Minutos reloj semanales", keys: ["minutos_reloj_semanales", "minutos_reloj"], unit: "" },
      { label: "Puntos salariales", keys: ["puntos_salariales", "puntos_nomenclador", "puntaje_salarial", "puntos"], unit: "" },
      { label: "Puntos de incompatibilidad", keys: ["puntaje_incompatibilidad", "puntos_incompatibilidad", "puntaje_compatibilidad"], unit: "" },
    ];
    const comparisons = metrics.map((metric) => {
      const values = selected.map((item) => getNomenclatorNumber(item.record, metric.keys));
      if (values.length !== 2 || values.some((value) => value === null)) return `${metric.label}: no hay datos compatibles en todos los registros para comparar.`;
      const difference = Math.abs(values[0]! - values[1]!);
      if (values[0] === values[1]) return `${metric.label}: mismo valor (${values[0]}).`;
      const higher = values[0]! > values[1]! ? 0 : 1;
      return `${metric.label}: ${label(selected[higher])} registra ${difference} más que ${label(selected[1 - higher])}.`;
    });
    const answer = selected.map((item) => renderNomenclatorRecord(item.chunk, item.record, false)).join("\n\n") + `\n\nDiferencias registradas:\n${comparisons.join("\n")}`;
    return { answer, chunks: selected.map((item) => item.chunk) };
  }

  const selected = uniqueCandidates(candidates.filter((candidate) => matchesSegment(candidate, pregunta)));
  if (selected.length === 1) return { answer: renderNomenclatorRecord(selected[0].chunk, selected[0].record, false), chunks: [selected[0].chunk] };
  if (selected.length > 1) {
    const requestedMetricPatterns: Array<{ label: string; keys: string[]; requested: boolean }> = [
      { label: "Horas reloj semanales", keys: ["horas_reloj_semanales"], requested: /horas? reloj|carga horaria/.test(text) },
      { label: "Horas cátedra semanales", keys: ["horas_catedra_semanales", "horas_catedra"], requested: /horas? catedra/.test(text) },
      { label: "Minutos reloj semanales", keys: ["minutos_reloj_semanales", "minutos_reloj"], requested: /minutos? reloj/.test(text) },
      { label: "Puntos salariales", keys: ["puntos_salariales", "puntos_nomenclador", "puntaje_salarial", "puntos"], requested: /\bpuntos? salariales?\b|\bpuntaje salarial\b|\bpuntos? de (?:sueldo|salario|nomenclador)\b|\bpuntos?\b(?!\s+(?:de\s+)?incompatibilidad\b)/.test(text) },
      { label: "Puntos de incompatibilidad", keys: ["puntaje_incompatibilidad", "puntos_incompatibilidad", "puntaje_compatibilidad"], requested: /incompatibilidad/.test(text) },
    ].filter((metric) => metric.requested);
    const identicalRequestedMetrics = requestedMetricPatterns.length > 0 && requestedMetricPatterns.every((metric) => {
      const values = selected.map((item) => getNomenclatorNumber(item.record, metric.keys));
      return values.every((value) => value !== null) && new Set(values).size === 1;
    });
    if (identicalRequestedMetrics) {
      const categories = Array.from(new Set(selected.map((item) => `${item.category}${item.record.nivel_educativo ? ` — ${item.record.nivel_educativo}` : item.record.nivel_modalidad ? ` — ${item.record.nivel_modalidad}` : ""}`)));
      const metrics = requestedMetricPatterns.map((metric) => `${metric.label}: ${getNomenclatorNumber(selected[0].record, metric.keys)}`);
      const norms = Array.from(new Set(selected.map((item) => String(item.record.normativa || item.record.documento || item.chunk.referencia))));
      const cargo = selected[0].roleAnchor === "vicedirector" ? "Vicedirector" : selected[0].roleAnchor;
      return { answer: [`Cargo: ${cargo}`, `Registros compatibles: ${categories.join("; ")}`, ...metrics, `Base normativa: ${norms.join("; ")}`].join("\n"), chunks: selected.map(({ chunk }) => chunk) };
    }
    const options = selected.slice(0, 8).map(alternativeLabel);
    const more = selected.length > 8 ? ` y ${selected.length - 8} alternativas más` : "";
    return { answer: `Encontré ${selected.length} registros compatibles. Alternativas: ${options.join("; ")}${more}. ${clarificationPrompt(selected)}`, chunks: selected.map(({ chunk }) => chunk), clarification: true };
  }
  return null;
}

function toSearchHits(
  chunks: LocalChunk[],
  pregunta: string,
  dominio: DominioBackend
): SearchHit[] {
  return chunks.map((chunk) => ({
    filename: chunk.filename,
    score: scoreChunk(chunk, pregunta, dominio),
    text: truncateText(chunk.text, 1200),
  }));
}

function toArticulos(chunks: LocalChunk[]): BackendArticulo[] {
  return chunks.map((chunk) => ({
    articulo: chunk.articulo,
    titulo_articulo: chunk.descripcion || chunk.titulo,
    resumen: truncateText(
      chunk.descripcion || chunk.titulo || chunk.text,
      chunk.descripcion || chunk.titulo ? 320 : 420,
    ),
    texto: truncateText(chunk.text, 1800),
    fuente: chunk.referencia,
    otorgante: chunk.otorgante,
    interviniente: chunk.interviniente,
    seccion: chunk.seccion,
    nivel: chunk.nivel,
    tipo: chunk.tipo,
  }));
}

function getGroqClient(): OpenAI | null {
  if (workflowTestDependencies.groqClient !== undefined) return workflowTestDependencies.groqClient;
  const apiKey = getEnv("GROQ_API_KEY");

  if (!apiKey) return null;

  return new OpenAI({
    apiKey,
    baseURL: getEnv("GROQ_BASE_URL") || "https://api.groq.com/openai/v1",
    timeout: 10000,
    maxRetries: 0,
  });
}

function buildGroqSystemPrompt(): string {
  return [
    "Sos el Asistente Virtual de SiDCa. Respondé en español argentino claro y directo, usando exclusivamente los fragmentos entregados. No inventes normas, requisitos, plazos, autoridades, trámites, contactos ni datos faltantes; si falta respaldo, explicitalo. No uses conocimiento externo ni menciones proveedores o tecnología. Preferí respuestas breves y citá la norma/artículo respaldados.",
    "Si la consulta identifica una norma y un artículo, el fragmento marcado como evidencia normativa principal es la base obligatoria de la respuesta. Leelo antes de responder; los fragmentos complementarios solo aclaran referencias internas y nunca lo reemplazan. No afirmes que falta o no está disponible una disposición que aparece íntegra en el contexto. Si el contexto principal no alcanza para resolver una parte personal, separá la regla documentada de los datos faltantes del caso.",
    "Separá datos/cantidades del usuario de plazos normativos y atribuile cada cifra al artículo correspondiente. Conservá umbrales exactos, negaciones, consecuencias y condiciones de las excepciones; distinguí acumulación de recuperación. No contradigas en la conclusión el texto citado. Usá solo complementos necesarios y respondé breve y directo.",
    "Para trámites, indicá pasos solo si están documentados; si no, reconocé la limitación y recomendá consultar a SiDCa. En servicios, priorizá respuesta_sugerida, ubicación, contactos y enlaces del fragmento, sin alterar números ni mezclar áreas.",
    "Licencias: razones particulares = art. 52; asuntos particulares = art. 45, no son intercambiables. Corto tratamiento: arts. 16-17; largo: 20-22; familiar: 30; maternidad: 27; duelo: 48; clima: 49; capacitación: 34/41; exámenes: 35; superposición: 53-54. Respetá unidades y condiciones literales; no calcules derechos individuales sin datos suficientes.",
    "Inasistencias injustificadas: distinguí art. 85 (cinco o más días laborales consecutivos) de art. 86 (diez no consecutivos en el año); considerá descuento del art. 80 y sanciones del 84 si aparecen. Si no se indica continuidad, explicá ambos escenarios. No afirmes que una solicitud individual es requisito si la norma no lo dice.",
    "Para nomencladores, mantené separados horas reloj, horas cátedra, minutos, puntos salariales e incompatibilidad; no combines instituciones, jornadas ni registros POF. Si la consulta es ambigua, pedí precisión. No confundas suplente, interino y titular; para niveles, priorizá el anexo pertinente. No presentes texto derogado/sustituido como vigente ni reconstruyas fragmentos truncados.",
  ].join(" ");
}

function parseProviderDelaySeconds(value: unknown): number {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) return value;
  const text = String(value || "").trim();
  if (!text) return 0;
  const numeric = Number(text);
  if (Number.isFinite(numeric) && numeric > 0) return numeric;
  const date = Date.parse(text);
  if (Number.isFinite(date)) return Math.max(0, (date - Date.now()) / 1000);
  let seconds = 0;
  for (const match of text.matchAll(/(\d+(?:\.\d+)?)\s*(d|h|m|s)/gi)) {
    const value = Number(match[1]);
    const unit = match[2].toLowerCase();
    seconds += value * (unit === "d" ? 86400 : unit === "h" ? 3600 : unit === "m" ? 60 : 1);
  }
  return seconds;
}

function isComplexRetrievalQuery(pregunta: string): boolean {
  const text = normalizeText(pregunta);
  return /\b(?:explica|explicar|explicame|recupera|recuperar|alternativas?|comparar|comparacion|compara|comparan|comparando|comparado|diferencia|diferencias|relacion|entre|versus|contra|modificar|modifica|modificacion|modificaciones|reemplazar|reemplaza|reemplazo|reemplazado|ademas|por un lado|por otro lado)\b/.test(text) ||
    parseNormativeReferences(pregunta).length > 1 || extractArticleNumbersFromQuery(pregunta).length > 1;
}

function shouldFocusSingleNormativeArticleContext(question: string, parsedQuestion: ParsedQuestion,
  targets: RequestedNormativeTarget[] | undefined): boolean {
  const normalized = normalizeText(question);
  return Boolean(targets?.length === 1 && isNormativeInterpretationRequest(question)
    && parseNormativeReferences(question).length === 1
    && extractNormArticleAssociations(question).length === 1
    && extractArticleNumbersFromQuery(question).length === 1
    && parsedQuestion.options.length === 0
    && !/\b(?:compar\w*|diferencias?|versus|vs|contra)\b/.test(normalized)
    && !/\b(?:autoridad|funcionario|otorgante|anexo ii|resumen|sintesis)\b/.test(normalized));
}

async function acquireGroqQueueSlot(): Promise<() => void> {
  if (groqQueueDepth >= GROQ_MAX_QUEUED_REQUESTS) {
    const error: any = new Error("La cola local de Groq está saturada.");
    error.code = "provider_queue_saturated";
    throw error;
  }
  const previous = groqQueue;
  let release!: () => void;
  groqQueue = new Promise<void>((resolve) => { release = resolve; });
  groqQueueDepth++;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const acquired = await Promise.race([
    previous.then(() => true, () => true),
    new Promise<boolean>((resolve) => { timer = setTimeout(() => resolve(false), GROQ_QUEUE_WAIT_TIMEOUT_MS); }),
  ]);
  if (timer) clearTimeout(timer);
  if (!acquired) {
    groqQueueDepth--;
    // Mantiene el orden de los siguientes turnos, sin bloquear esta solicitud.
    void previous.then(release, release);
    const error: any = new Error("Se agotó el tiempo máximo de espera en la cola de Groq.");
    error.code = "provider_queue_timeout";
    throw error;
  }
  groqQueueDepth--;
  return release;
}

type GroqGeneration = {
  text: string;
  finishReason: string;
  completionTokens: number | null;
  status: number;
  evidenceChunks?: LocalChunk[];
};

function respuestaPareceIncompleta(
  text: string,
  finishReason: string,
): boolean {
  const clean = text.trim();

  if (!clean || finishReason === "length") return true;

  const markdownMarkers = (clean.match(/\*\*|`/g) || []).length;
  if (markdownMarkers % 2 !== 0) return true;

  if (/(?:^|\s)(?:artículo|articulo|art\.)$/i.test(clean)) return true;
  if (/[,:;]\s*$/.test(clean)) return true;

  return false;
}

async function solicitarGeneracionGroq(
  client: OpenAI,
  model: string,
  maxTokens: number,
  pregunta: string,
  dominio: DominioBackend,
  context: string,
  referencias: string[],
  retryInstruction = "",
): Promise<GroqGeneration> {
  const reasoningOptions = model.startsWith("openai/gpt-oss-")
    ? {
        reasoning_effort: "low",
        include_reasoning: false,
      }
    : {};

  const requestBody: any = {
    model,
    temperature: 0.12,
    max_tokens: maxTokens,
    ...reasoningOptions,
    messages: [
      {
        role: "system",
        content: buildGroqSystemPrompt(),
      },
      {
        role: "user",
        content:
          `Dominio detectado: ${dominio}\n\n` +
          `Consulta del docente:\n${pregunta}\n\n` +
          `Fragmentos recuperados:\n\n${context}\n\n` +
          `Fuentes disponibles para citar al final: ${referencias.join(" | ")}\n\n` +
          "Redactá una respuesta clara, precisa y directa. No uses información externa a los fragmentos." +
          retryInstruction,
      },
    ],
  };
  const response: any = await client.chat.completions.create(requestBody);

  const content = response?.choices?.[0]?.message?.content;
  const finishReason = String(response?.choices?.[0]?.finish_reason || "unknown");
  const completionTokens = Number.isFinite(response?.usage?.completion_tokens)
    ? Number(response.usage.completion_tokens)
    : null;
  const promptTokens = Number.isFinite(response?.usage?.prompt_tokens)
    ? Number(response.usage.prompt_tokens)
    : null;
  const totalTokens = Number.isFinite(response?.usage?.total_tokens)
    ? Number(response.usage.total_tokens)
    : null;
  const text = typeof content === "string" ? content.trim() : "";

  console.log("[groqWorkflow] usage", {
    promptTokens,
    finishReason,
    completionTokens,
    totalTokens,
  });

  if (!text) {
    throw new Error("Groq no devolvió contenido utilizable.");
  }

  return {
    text,
    finishReason,
    completionTokens,
    status: Number(response?.status || 200),
  };
}

async function askGroq(
  pregunta: string,
  dominio: DominioBackend,
  chunks: LocalChunk[]
): Promise<GroqGeneration> {
  if (groqCooldownUntil > workflowNow()) {
    const error: any = new Error(`Groq en período de enfriamiento: ${groqCooldownReason || "rate_limit"}`);
    error.status = 429;
    error.cooldownUntil = groqCooldownUntil;
    throw error;
  }

  const client = getGroqClient();

  if (!client) {
    throw new Error("Falta GROQ_API_KEY.");
  }

  const model = getEnv("GROQ_MODEL") || "openai/gpt-oss-20b";
  const configuredMaxTokens = Number(getEnv("GROQ_MAX_TOKENS") || 900);
  const complexQuery = isComplexRetrievalQuery(pregunta)
    && (/\b(?:compara|comparar|comparaci[oó]n|diferencias?|contrasta|versus|vs)\b/i.test(normalizeText(pregunta))
      || extractArticleNumbersFromQuery(pregunta).length > 1
      || parseNormativeReferences(pregunta).length > 1);
  const maxTokens = complexQuery ? Math.min(Math.max(configuredMaxTokens, 1200), 1800) : Math.min(configuredMaxTokens, 600);
  const primaryTargets = extractNormArticleAssociations(pregunta).length > 0
    ? resolveRequestedNormativeTargets(pregunta, chunks)?.targets || []
    : [];
  const primaryIds = new Set(primaryTargets.map(({ chunk }) => chunk.id));
  let contextChunks = [...chunks];
  let context = buildContext(contextChunks, pregunta);
  let referencias = Array.from(new Set(contextChunks.map((chunk) => chunk.referencia)));
  const providerStartedAt = Date.now();
  const estimateInput = () => Math.ceil((buildGroqSystemPrompt().length + context.length + pregunta.length + referencias.join(" | ").length + 400) / 4);
  let estimatedInputTokens = estimateInput();
  let estimatedCombinedTokens = estimatedInputTokens + maxTokens;
  let discardedForBudget = 0;
  while (estimatedCombinedTokens > GROQ_ESTIMATED_TPM_BUDGET) {
    let removableIndex = -1;
    for (let index = contextChunks.length - 1; index >= 0; index -= 1) {
      if (!primaryIds.has(contextChunks[index].id) && contextChunks.length > 1) { removableIndex = index; break; }
    }
    if (removableIndex < 0) break;
    const [removed] = contextChunks.splice(removableIndex, 1);
    discardedForBudget += 1;
    context = buildContext(contextChunks, pregunta);
    referencias = Array.from(new Set(contextChunks.map((chunk) => chunk.referencia)));
    estimatedInputTokens = estimateInput();
    estimatedCombinedTokens = estimatedInputTokens + maxTokens;
    console.warn("[groqWorkflow] context_complement_dropped_for_budget", { tipo: removed.kind,
      articulo: removed.articulo || undefined, sourceId: removed.sourceId || undefined });
  }
  const protectedArticles = primaryTargets.map(({ norm, article }) => `${normativeIdentityKey(norm)}|${article}`);
  console.log("[groqWorkflow] provider_request", { dominio, model, fragmentosRecuperados: chunks.length,
    fragmentosEnviados: contextChunks.length, articulosProtegidos: protectedArticles, descartadosPorPresupuesto: discardedForBudget,
    maxTokens, estimatedInputTokens, estimatedCombinedTokens, estimatedBudget: GROQ_ESTIMATED_TPM_BUDGET, estimatedBy: "chars_div_4" });
  if (estimatedCombinedTokens > GROQ_ESTIMATED_TPM_BUDGET) {
    const error: any = new Error("El contexto completo más la salida solicitada excede el presupuesto estimado por solicitud.");
    error.code = "context_budget_exceeded";
    throw error;
  }
  const release = await acquireGroqQueueSlot();
  try {
  if (groqCooldownUntil > workflowNow()) {
    const error: any = new Error(`Groq en período de enfriamiento: ${groqCooldownReason || "rate_limit"}`);
    error.status = 429;
    throw error;
  }
  let first: GroqGeneration;
  try {
    first = await solicitarGeneracionGroq(client, model, maxTokens, pregunta, dominio, context, referencias);
  } catch (error: any) {
    const headers = error?.headers || error?.response?.headers;
    let retryAfterSeconds = 0;
    try {
      retryAfterSeconds = parseProviderDelaySeconds(typeof headers?.get === "function" ? headers.get("retry-after") : headers?.["retry-after"] || error?.retryAfter || 0);
    } catch { retryAfterSeconds = 0; }
    if (!isRateLimitError(error) || retryAfterSeconds <= 0 || retryAfterSeconds > 1) throw error;
    const jitterMs = 100 + Math.floor(Math.random() * 250);
    console.warn("[groqWorkflow] provider_retry", { reason: "short_rate_limit", retryAfterSeconds, jitterMs, model });
    await new Promise((resolve) => setTimeout(resolve, retryAfterSeconds * 1000 + jitterMs));
    first = await solicitarGeneracionGroq(client, model, maxTokens, pregunta, dominio, context, referencias);
  }

  if (!respuestaPareceIncompleta(first.text, first.finishReason)) {
    console.log("[groqWorkflow] provider_complete", { dominio, model, duracionMs: Date.now() - providerStartedAt,
      finishReason: first.finishReason });
    return { ...first, evidenceChunks: projectPromptEvidenceChunks(contextChunks, pregunta) };
  }

  console.warn("[groqWorkflow] generation_retry", {
    reason: first.finishReason === "length" ? "max_tokens" : "incomplete_text",
  });

  const retryMaxTokens = Math.min(Math.max(maxTokens + 300, Math.ceil(maxTokens * 1.5)), 1800);
  const estimatedRetryTotalTokens = estimatedCombinedTokens + estimatedInputTokens + retryMaxTokens;
  if (estimatedRetryTotalTokens > GROQ_ESTIMATED_TPM_BUDGET) {
    const error: any = new Error("El reintento por respuesta incompleta excede el presupuesto estimado acumulado.");
    error.code = "context_budget_exceeded";
    throw error;
  }
  console.log("[groqWorkflow] generation_retry_budget", { estimatedRetryTotalTokens, estimatedBudget: GROQ_ESTIMATED_TPM_BUDGET, estimatedBy: "chars_div_4" });
  const retry = await solicitarGeneracionGroq(
    client,
    model,
    retryMaxTokens,
    pregunta,
    dominio,
    context,
    referencias,
    " Respondé de forma completa y cerrá todas las frases y marcas Markdown antes de terminar.",
  );

  if (respuestaPareceIncompleta(retry.text, retry.finishReason)) {
    throw new Error("Groq devolvió una respuesta incompleta.");
  }

  console.log("[groqWorkflow] provider_complete", { dominio, model, duracionMs: Date.now() - providerStartedAt,
    finishReason: retry.finishReason, retriedIncomplete: true });
  return { ...retry, evidenceChunks: projectPromptEvidenceChunks(contextChunks, pregunta) };
  } catch (error: any) {
    if (isRateLimitError(error)) {
      const message = String(error?.message || "").toLowerCase();
      const providerCode = String(error?.code || error?.error?.code || error?.type || "").toLowerCase();
      const headers = error?.headers || error?.response?.headers;
      const getHeader = (name: string) => {
        try { return typeof headers?.get === "function" ? headers.get(name) : headers?.[name] ?? headers?.[name.toLowerCase()]; }
        catch { return undefined; }
      };
      const retryAfter = parseProviderDelaySeconds(getHeader("retry-after") || error?.retryAfter || 0);
      // Groq documenta las cabeceras genéricas requests=RPD y tokens=TPM; las variantes day/minute son opcionales.
      const dailyRequestRemaining = getHeader("x-ratelimit-remaining-requests-day") ?? getHeader("x-ratelimit-remaining-requests");
      const dailyTokenRemaining = getHeader("x-ratelimit-remaining-tokens-day");
      const minuteRequestRemaining = getHeader("x-ratelimit-remaining-requests-minute");
      const minuteTokenRemaining = getHeader("x-ratelimit-remaining-tokens-minute") ?? getHeader("x-ratelimit-remaining-tokens");
      const dailyRequestLimit = getHeader("x-ratelimit-limit-requests-day") ?? getHeader("x-ratelimit-limit-requests");
      const dailyTokenLimit = getHeader("x-ratelimit-limit-tokens-day");
      const explicitDaily = /(?:requests?|tokens?)\s*(?:per|\/|a)\s*day|daily|requests_per_day|tokens_per_day|quota.*day/.test(`${message} ${providerCode}`);
      const explicitMinute = /(?:requests?|tokens?)\s*(?:per|\/|a)\s*minute|rpm|tpm|requests_per_minute|tokens_per_minute/.test(`${message} ${providerCode}`);
      const dailyTokenExhausted = /tokens?\s*(?:per|\/|a)\s*day|tpd|tokens_per_day/.test(`${message} ${providerCode}`) || (dailyTokenRemaining !== undefined && dailyTokenRemaining !== null && Number(dailyTokenRemaining) <= 0);
      const dailyRequestExhausted = /requests?\s*(?:per|\/|a)\s*day|rpd|requests_per_day/.test(`${message} ${providerCode}`) || (!explicitMinute && dailyRequestRemaining !== undefined && dailyRequestRemaining !== null && Number(dailyRequestRemaining) <= 0);
      const dailyExhausted = explicitDaily || dailyTokenExhausted || dailyRequestExhausted;
      const tpmExhausted = /tokens?\s*(?:per|\/|a)\s*minute|tpm|tokens_per_minute/.test(`${message} ${providerCode}`) || (minuteTokenRemaining !== undefined && minuteTokenRemaining !== null && Number(minuteTokenRemaining) <= 0);
      const rpmExhausted = /requests?\s*(?:per|\/|a)\s*minute|rpm|requests_per_minute/.test(`${message} ${providerCode}`) || (minuteRequestRemaining !== undefined && minuteRequestRemaining !== null && Number(minuteRequestRemaining) <= 0);
      const rateKind = dailyExhausted
        ? (dailyTokenExhausted || (/token/.test(`${message} ${providerCode}`) && !dailyRequestExhausted) ? "tpd" : "rpd")
        : tpmExhausted ? "tpm" : rpmExhausted ? "rpm" : "rate_limit";
      const rateReset = dailyExhausted
        ? rateKind === "tpd"
          ? getHeader("x-ratelimit-reset-tokens-day")
          : getHeader("x-ratelimit-reset-requests-day") ?? getHeader("x-ratelimit-reset-requests")
        : tpmExhausted
          ? getHeader("x-ratelimit-reset-tokens-minute") ?? getHeader("x-ratelimit-reset-tokens")
          : getHeader("x-ratelimit-reset-requests-minute");
      const resetSeconds = parseProviderDelaySeconds(rateReset);
      const dailyLimitValue = Number(rateKind === "tpd" ? dailyTokenLimit : dailyRequestLimit);
      const providerCooldownSeconds = Math.max(retryAfter, resetSeconds);
      const safeFallbackSeconds = dailyExhausted ? (providerCooldownSeconds > 0 ? 0 : 24 * 60 * 60) : 2;
      const cooldownSeconds = Math.max(providerCooldownSeconds, safeFallbackSeconds);
      const cooldownMs = cooldownSeconds * 1000;
      groqCooldownUntil = workflowNow() + cooldownMs;
      groqCooldownReason = rateKind;
      console.warn("[groqWorkflow] provider_circuit_open", { reason: groqCooldownReason, retryAfterSeconds: Math.ceil(cooldownMs / 1000),
        limit: Number.isFinite(dailyLimitValue) ? dailyLimitValue : undefined,
        remaining: rateKind === "tpd" ? Number(dailyTokenRemaining) : rateKind === "rpd" ? Number(dailyRequestRemaining) : rateKind === "tpm" ? Number(minuteTokenRemaining) : Number(minuteRequestRemaining),
        resetSeconds: resetSeconds || undefined, providerRetryAfterSeconds: retryAfter || undefined, model });
    } else if (Number(error?.status || error?.response?.status) === 404) {
      console.warn("[groqWorkflow] provider_model_not_found", { model });
    }
    throw error;
  } finally {
    release();
  }
}

function isRateLimitError(error: any): boolean {
  const status = Number(error?.status || error?.response?.status || error?.code);
  const message = String(error?.message || "").toLowerCase();

  return status === 429 || message.includes("rate limit") || message.includes("429");
}

function extractCitedArticleRefs(text: string): string[] {
  const normalized = normalizeText(text);
  const refs = new Set<string>();
  const patterns = [
    /\b(?:articulos?|arts?)\s+([0-9]+(?:\s*(?:y|e|,)\s*[0-9]+)*)/g,
  ];

  for (const pattern of patterns) {
    for (const match of normalized.matchAll(pattern)) {
      for (const ref of String(match[1] || "").match(/\d+/g) || []) {
        refs.add(ref);
      }
    }
  }

  return Array.from(refs);
}

function citedArticlesAreSupported(
  respuesta: string,
  chunks: LocalChunk[]
): boolean {
  const cited = extractCitedArticleRefs(respuesta);
  if (!cited.length) return true;

  const available = getAvailableArticleNumbers(chunks);
  return cited.every((ref) => citedArticleNumberSupported(respuesta, chunks, ref, available));
}

function getAvailableArticleNumbers(chunks: LocalChunk[]): Set<string> {
  return new Set(chunks.flatMap((chunk) => [
    ...(chunk.articleRefs || []),
    ...(String(chunk.articulo || "").match(/\d+/g) || []),
  ].map(String)));
}

function citedArticleNumberSupported(answer: string, chunks: LocalChunk[], article: string, available = getAvailableArticleNumbers(chunks)): boolean {
  const associatedPairs = extractNormArticleAssociations(answer).filter((pair) => pair.article === article);
  if (associatedPairs.length) {
    return associatedPairs.every((pair) => normativeArticlePairSupported(answer, chunks, pair.norm, pair.article));
  }
  return available.has(article);
}

function citedNormsAreSupported(answer: string, chunks: LocalChunk[]): boolean {
  const citations = parseNormativeReferences(answer);
  if (!citations.length) return true;
  return citations.every((citation) => chunks.some((chunk) => chunkMatchesNormativeReference({
    sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
    jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
  }, citation)));
}

function citedNormArticlePairsAreSupported(answer: string, chunks: LocalChunk[]): boolean {
  const pairs = extractNormArticleAssociations(answer);
  return pairs.every(({ norm, article }) => normativeArticlePairSupported(answer, chunks, norm, article));
}

type TemporalQuantity = { value: number; unit: string; start: number; end: number; clause: string; context: string[] };

const spanishCardinals: Record<string, number> = {
  cero: 0, un: 1, uno: 1, una: 1, dos: 2, tres: 3, cuatro: 4, cinco: 5, seis: 6, siete: 7, ocho: 8, nueve: 9,
  diez: 10, once: 11, doce: 12, trece: 13, catorce: 14, quince: 15, dieciseis: 16, diecisiete: 17,
  dieciocho: 18, diecinueve: 19, veinte: 20, veintiuno: 21, veintiun: 21, veintiuna: 21, veintidos: 22,
  veintitres: 23, veinticuatro: 24, veinticinco: 25, veintiseis: 26, veintisiete: 27, veintiocho: 28,
  veintinueve: 29, treinta: 30, cuarenta: 40, cincuenta: 50, sesenta: 60, setenta: 70, ochenta: 80,
  noventa: 90, cien: 100, ciento: 100,
};

function parseSpanishCardinal(value: string): number | null {
  const normalized = normalizeStructuredEvidence(value).replace(/[()]/g, " ").trim().replace(/\s+/g, " ");
  if (/^\d+$/.test(normalized)) return Number(normalized);
  const words = normalized.split(/\s+y\s+|\s+/).filter(Boolean);
  if (words.length === 1) return Object.prototype.hasOwnProperty.call(spanishCardinals, words[0]) ? spanishCardinals[words[0]] : null;
  if (words.length === 2 && words[0] === "ciento") {
    const tail = parseSpanishCardinal(words[1]);
    return tail === null ? null : 100 + tail;
  }
  if (words.length === 2 && Object.prototype.hasOwnProperty.call(spanishCardinals, words[0])
    && spanishCardinals[words[0]] >= 30 && spanishCardinals[words[0]] < 100
    && Object.prototype.hasOwnProperty.call(spanishCardinals, words[1]) && spanishCardinals[words[1]] < 10) {
    return spanishCardinals[words[0]] + spanishCardinals[words[1]];
  }
  return null;
}

function normalizeQuantityText(value: string): string {
  return (value || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9.!?;:,\n\s()%]/g, " ").replace(/[ \t]+/g, " ");
}

function temporalQuantityMentions(text: string): TemporalQuantity[] {
  const normalized = normalizeQuantityText(text);
  const units = "(dias?(?:\\s+(?:corridos|habiles|laborables|calendario))?|mes(?:es)?|anos?|semanas?|horas?|minutos?)";
  const cardinal = Object.keys(spanishCardinals).sort((a, b) => b.length - a.length).join("|");
  const word = `(?:ciento\\s+(?:\\d+|${cardinal})|(?:${cardinal})(?:\\s+y\\s+(?:${cardinal}))?)`;
  const number = `(?:\\d+|${word})(?:\\s*\\(\\s*(?:\\d+|${word})\\s*\\))?`;
  const expression = new RegExp(`\\b(${number})\\s*${units}\\b`, "g");
  const matches: TemporalQuantity[] = [];
  const rawMatches = Array.from(normalized.matchAll(expression));
  const sentenceBounds = (position: number, end: number) => {
    const starts = [".", ";", "!", "?", "\n"].map((stop) => normalized.lastIndexOf(stop, position - 1));
    const sentenceStart = Math.max(...starts) + 1;
    const endings = [".", ";", "!", "?", "\n"].map((stop) => normalized.indexOf(stop, end)).filter((index) => index >= 0);
    return { start: sentenceStart, end: endings.length ? Math.min(...endings) : normalized.length };
  };
  const connector = new RegExp(`(?:\\(\\s*|,\\s*|\\b(?:y|e|pero|mas|ademas|asimismo)\\s+(?:(?:por\\s+otro\\s+lado|tambien)\\s+)?(?:hasta\\s+)?)(?=${number}\\s*${units}\\b)`, "g");
  const segmentFor = (match: RegExpMatchArray) => {
    const start = match.index || 0;
    const end = start + match[0].length;
    const bounds = sentenceBounds(start, end);
    const cuts = Array.from(normalized.slice(bounds.start, bounds.end).matchAll(connector), (cut) => ({
      start: bounds.start + (cut.index || 0), end: bounds.start + (cut.index || 0) + cut[0].length,
    }));
    const prior = cuts.filter((cut) => cut.end <= start).at(-1);
    const next = cuts.find((cut) => cut.start >= end);
    return normalized.slice(prior?.end ?? bounds.start, next?.start ?? bounds.end).trim();
  };
  for (const match of rawMatches) {
    const rawNumber = match[1];
    const bracket = rawNumber.match(/\(([^)]+)\)/);
    const primary = parseSpanishCardinal(rawNumber.replace(/\([^)]*\)/, "").trim());
    const alternate = bracket ? parseSpanishCardinal(bracket[1]) : null;
    if (primary === null || (bracket && alternate !== null && alternate !== primary)) continue;
    const unitText = normalizeText(match[2] || "");
    const unit = unitText.startsWith("dia") ? `dia:${unitText.split(/\s+/)[1] || "sin_calificador"}` : unitText.replace(/s$/, "");
    const start = match.index || 0;
    const end = start + match[0].length;
    const clause = segmentFor(match);
    const words: string[] = clause.match(/[a-z0-9]+/g) || [];
    const localStart = Math.max(0, words.indexOf(rawNumber.split(/\s+/)[0]) - 24);
    const numericStopWords = new Set<string>(Object.keys(spanishCardinals));
    const generic = new Set<string>(["articulo", "articulos", "decreto", "ley", "norma", "licencia", "licencias", "renovacion", "renovar", "proceder", "procede", "establece", "establecen", "dispone", "disponen", "indica", "indican", "menciona", "mencionas", "senala", "senalan", "concede", "otorga", "otorgara", "corresponde", "deben", "debe", "debera", "deberan", "pasar", "transcurrir", "transcurrido", "transcurridos", "dias", "dia", "mes", "meses", "ano", "anos", "semana", "semanas", "hora", "horas", "minuto", "minutos", "hasta", "desde", "despues", "luego", "por", "para", "segun", "este", "esta", "del", "las", "los", "una", "uno", "que"]);
    const conditionMarkers = new Set<string>(["no", "sin", "con", "excepto", "salvo", "nunca", "ni"]);
    const context = words.slice(localStart, Math.min(words.length, localStart + 48))
      .filter((token) => (token.length > 3 || conditionMarkers.has(token)) && !numericStopWords.has(token) && !generic.has(token) && !/^\d+$/.test(token));
    matches.push({ value: primary, unit, start, end, clause, context });
  }
  return matches;
}

function quantityContextMatches(claim: TemporalQuantity, source: TemporalQuantity): boolean {
  if (!claim.context.length) return true;
  const sourceTerms = source.context;
  const sameTerm = (term: string) => sourceTerms.some((candidate) => candidate === term || (candidate.length >= 5 && term.length >= 5
    && (candidate.startsWith(term) || term.startsWith(candidate))));
  const cues = (clause: string) => {
    const text = normalizeText(clause);
    const found = new Set<string>();
    if (/\b(?:agot\w*|termino maximo|plazo maximo)\b/.test(text)) found.add("agotamiento_maximo");
    if (/\breinteg\w*/.test(text)) found.add("reintegro");
    if (/\bperiodos? discontinu\w*/.test(text)) found.add("periodo_discontinuo");
    if (/\b(?:sin haber hecho uso|sin uso|no medie.{0,50}uso)\b/.test(text)) found.add("sin_uso");
    if (/\bcon uso\b/.test(text)) found.add("con_uso");
    if (/\bprematur\w*/.test(text)) found.add("prematuridad");
    if (/\bmultiples?\b/.test(text)) found.add("nacimiento_multiple");
    if (/\b(?:maternidad|embarazo)\b/.test(text)) found.add("maternidad");
    if (/\b(?:paternidad|nacimiento de hijo)\b/.test(text)) found.add("paternidad");
    if (/\b(?:50\s*%|(?:al|del)\s+50\b|cincuenta por ciento|mitad de haberes|goce parcial)\b/.test(text)) found.add("goce_parcial");
    if (/\b(?:con (?:goce|percepcion)|goce integro|remunerad\w*)\b/.test(text)) found.add("con_goce");
    if (/\b(?:sin (?:goce|haberes|percepcion)|no remunerad\w*)\b/.test(text)) found.add("sin_goce");
    return found;
  };
  const claimCues = cues(claim.clause);
  const sourceCues = cues(source.clause);
  if ([...claimCues].some((cue) => !sourceCues.has(cue))) return false;
  if (claimCues.has("goce_parcial") && (sourceCues.has("con_goce") || sourceCues.has("sin_goce"))) return false;
  if (!claimCues.has("goce_parcial") && sourceCues.has("goce_parcial")
    && (claimCues.has("con_goce") || claimCues.has("sin_goce"))) return false;
  if (claimCues.has("con_uso") && sourceCues.has("sin_uso")) return false;
  if (claimCues.has("sin_uso") && sourceCues.has("con_uso")) return false;
  if (claim.context.length && !claim.context.some(sameTerm) && !claimCues.size) return false;
  const claimNegations = claim.context.filter((term) => ["no", "sin", "excepto", "salvo", "nunca", "ni"].includes(term));
  if (claimNegations.some((term) => !sourceTerms.includes(term))) return false;
  if (claim.context.includes("con") && sourceTerms.includes("sin") && claim.context.includes("uso") && sourceTerms.includes("uso")) return false;
  if (claim.context.includes("sin") && sourceTerms.includes("con") && claim.context.includes("uso") && sourceTerms.includes("uso")) return false;
  return true;
}

function normativeArticleSupportsQuantity(claim: TemporalQuantity, pair: NormArticleAssociation, chunks: LocalChunk[]): boolean {
  const documents = chunks.filter((chunk) => chunk.kind === "articulo" && articleMatches(chunk, pair.article)
    && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article) && !exactArticleControlNotice(chunk, pair.article));
  const evidenceClaims = documents.flatMap((chunk) => {
    const sourceText = getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text;
    const isolated = extractVerbatimArticleContent(chunk, pair.article) || sourceText;
    return temporalQuantityMentions(isolated);
  });
  const contextMatches = evidenceClaims.filter((source) => source.value === claim.value && quantityContextMatches(claim, source));
  if (claim.unit.startsWith("dia:") && claim.unit === "dia:sin_calificador") {
    const sourceQualifiers = new Set(contextMatches.filter((source) => source.unit.startsWith("dia:")).map((source) => source.unit));
    return sourceQualifiers.size === 1;
  }
  return contextMatches.some((source) => source.unit === claim.unit);
}

function numericValidationSegments(answer: string): Array<{ paragraphIndex: number; sentence: string; startsListItem: boolean }> {
  const segments: Array<{ paragraphIndex: number; sentence: string; startsListItem: boolean }> = [];
  for (const [paragraphIndex, paragraph] of answer.split(/\n\s*\n/).entries()) {
    for (const line of paragraph.split("\n")) {
      if (!line.trim()) continue;
      const startsListItem = /^\s*(?:[-*+]\s+|\d+[.)]\s+)/.test(line);
      // Protect the period in ordered-list markers from sentence splitting.
      const protectedLine = line.replace(/^(\s*\d+)\.(\s+)/, "$1\uE000$2");
      let firstSentenceOnLine = true;
      for (const rawSentence of protectedLine.split(/(?<=[.!?])\s+/)) {
        const sentence = rawSentence.replace(/\uE000/g, ".").trim();
        if (!sentence) continue;
        segments.push({ paragraphIndex, sentence, startsListItem: startsListItem && firstSentenceOnLine });
        firstSentenceOnLine = false;
      }
    }
  }
  return segments;
}

function documentedTemporalBoundaryIsMisstated(answer: string, question: string, chunks: LocalChunk[]): boolean {
  const pairs = [...extractNormArticleAssociations(question), ...extractNormArticleAssociations(answer)];
  const uniquePairs = pairs.filter((pair, index) => pairs.findIndex((candidate) => candidate.article === pair.article
    && normativeIdentityKey(candidate.norm) === normativeIdentityKey(pair.norm)) === index);
  for (const pair of uniquePairs) {
    const sourceText = chunks.filter((chunk) => chunk.kind === "articulo" && articleMatches(chunk, pair.article)
      && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article) && !exactArticleControlNotice(chunk, pair.article))
      .map((chunk) => extractVerbatimArticleContent(chunk, pair.article)
        || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text).join("\n");
    const source = normalizeText(sourceText);
    if (!/periodos? discontinu\w*/.test(source) || !/no medie.{0,100}sin haber hecho uso/.test(source)
      || !/de darse este supuesto/.test(source)) continue;
    const thresholds = temporalQuantityMentions(sourceText).filter((quantity) => quantity.unit === "ano"
      && /no medie.{0,100}sin haber hecho uso/.test(normalizeText(quantity.clause)));
    const answerQuantities = temporalQuantityMentions(answer);
    const normalizedAnswer = normalizeText(answer);
    const inversesResetConsequence = thresholds.some((threshold) => answerQuantities.some((claim) => {
      const clause = normalizeText(claim.clause);
      return claim.value === threshold.value && claim.unit === threshold.unit
        && /\bsi\b.{0,100}\bno\s+(?:media|transcurre\w*|existe|se cumple|se configura|se alcanza)\b/.test(clause)
        && /no seran considerados|se descartan|se pierden|derecho al lapso total|recupera el lapso total/.test(clause);
    }));
    if (inversesResetConsequence) return true;
    if (thresholds.some((threshold) => answerQuantities.some((claim) => claim.value === threshold.value
      && claim.unit === threshold.unit && /\b(?:mas de|mayor(?:es)? a|superior(?:es)? a)\b/.test(normalizeText(claim.clause))
      && /sin haber (?:hecho uso|usado)|sin uso/.test(normalizeText(claim.clause))
      && /periodos? discontinu\w*/.test(normalizedAnswer)
      && /acumul\w*|pierde|perdid\w*|no seran considerados/.test(normalizedAnswer)))) return true;
  }
  return false;
}

function calendarEndExceptionScopes(answer: string): string[] {
  const normalized = normalizeText(answer);
  return Array.from(normalized.matchAll(/finalizacion del calendario escolar|fin del calendario escolar/g), (match) => {
    const start = match.index || 0;
    return normalized.slice(Math.max(0, start - 120), start + match[0].length + 220);
  });
}

function calendarExceptionScopeStatus(scope: string): { contradicts: boolean; supports: boolean } {
  const discontinuous = Array.from(scope.matchAll(/\b(?:por\s+)?periodos? discontinu\w*/g));
  const deniesDiscontinuous = discontinuous.some((match) => {
    const prefix = scope.slice(Math.max(0, (match.index || 0) - 75), match.index || 0);
    return /\b(?:no|sin|nunca)\b[^.!?]{0,70}$/.test(prefix);
  });
  const deniesContinuous = /\b(?:no|sin|nunca)\b[^.!?]{0,75}\b(?:periodos?(?:\s+(?:sean|deban ser))?\s+continu\w*|continuidad)\b|\b(?:periodos?(?:\s+(?:sean|deban ser))?\s+continu\w*|continuidad)\b[^.!?]{0,75}\b(?:no|sin|nunca)\b/.test(scope);
  const assertsDiscontinuous = discontinuous.length > 0 && !deniesDiscontinuous;
  const assertsContinuous = /\bperiodos?(?:\s+(?:sean|deban ser))?\s+continu\w*/.test(scope) && !deniesContinuous;
  return { contradicts: assertsDiscontinuous || deniesContinuous, supports: assertsContinuous || deniesDiscontinuous };
}

function documentedContinuousPeriodConditionIsContradicted(answer: string, question: string, chunks: LocalChunk[]): boolean {
  const pairs = [...extractNormArticleAssociations(question), ...extractNormArticleAssociations(answer)];
  const uniquePairs = pairs.filter((pair, index) => pairs.findIndex((candidate) => candidate.article === pair.article
    && normativeIdentityKey(candidate.norm) === normativeIdentityKey(pair.norm)) === index);
  const exceptionScopes = calendarEndExceptionScopes(answer);
  if (!exceptionScopes.length) return false;
  const hasDocumentedCondition = uniquePairs.some((pair) => chunks.some((chunk) => chunk.kind === "articulo" && articleMatches(chunk, pair.article)
    && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article) && !exactArticleControlNotice(chunk, pair.article)
    && /finalizacion del calendario escolar.{0,100}por periodos continuos/.test(normalizeText(
      extractVerbatimArticleContent(chunk, pair.article) || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text))));
  return hasDocumentedCondition && exceptionScopes.some((scope) => calendarExceptionScopeStatus(scope).contradicts);
}

function omitsDocumentedContinuousPeriodCondition(answer: string, question: string, chunks: LocalChunk[]): boolean {
  const pairs = [...extractNormArticleAssociations(question), ...extractNormArticleAssociations(answer)];
  const uniquePairs = pairs.filter((pair, index) => pairs.findIndex((candidate) => candidate.article === pair.article
    && normativeIdentityKey(candidate.norm) === normativeIdentityKey(pair.norm)) === index);
  const exceptionScopes = calendarEndExceptionScopes(answer);
  if (!exceptionScopes.length) return false;
  const hasDocumentedCondition = uniquePairs.some((pair) => chunks.some((chunk) => chunk.kind === "articulo" && articleMatches(chunk, pair.article)
    && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article) && !exactArticleControlNotice(chunk, pair.article)
    && /finalizacion del calendario escolar.{0,100}por periodos continuos/.test(normalizeText(
      extractVerbatimArticleContent(chunk, pair.article) || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text))));
  return hasDocumentedCondition && exceptionScopes.some((scope) => !calendarExceptionScopeStatus(scope).supports);
}

function numericClaimDiagnostics(answer: string, question: string, chunks: LocalChunk[]): Array<Record<string, unknown>> {
  const findings: Array<Record<string, unknown>> = [];
  const queryPairs = extractNormArticleAssociations(question);
  const singleQueryPair = queryPairs.length === 1 ? queryPairs[0] : null;
  let currentParagraph = -1;
  let activePairs: NormArticleAssociation[] = [];
  for (const { paragraphIndex, sentence, startsListItem } of numericValidationSegments(answer)) {
      if (paragraphIndex !== currentParagraph) {
        currentParagraph = paragraphIndex;
        activePairs = singleQueryPair ? [singleQueryPair] : [];
      }
      if (startsListItem) activePairs = singleQueryPair ? [singleQueryPair] : [];
      const sentencePairs = extractNormArticleAssociations(sentence);
      const articles = extractCitedArticleRefs(sentence);
      if (sentencePairs.length) activePairs = sentencePairs;
      else if (parseNormativeReferences(sentence).length) activePairs = [];
      else if (articles.length && (activePairs.length || singleQueryPair)) {
        const norm = activePairs[0]?.norm || singleQueryPair!.norm;
        activePairs = articles.map((article) => ({ norm, article }));
      }
      if (hasUnparsedTemporalQuantity(sentence)) {
        findings.push({ reason: "unrecognized_quantity_expression" });
        continue;
      }
      for (const claim of temporalQuantityMentions(sentence)) {
        if (quantityIsExplicitlyUserProvided(claim, question)) continue;
        const pair = normativePairForQuantity(sentence, claim, activePairs, singleQueryPair);
        if (!pair || normativeArticleSupportsQuantity(claim, pair, chunks)
          || quantityIsGroundedRemainingCalculation(claim, sentence, question, pair, chunks)) continue;
        const evidence = chunks.filter((chunk) => chunk.kind === "articulo" && articleMatches(chunk, pair.article)
          && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article) && !exactArticleControlNotice(chunk, pair.article))
          .flatMap((chunk) => temporalQuantityMentions(extractVerbatimArticleContent(chunk, pair.article)
            || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text));
        const sameAmount = evidence.filter((source) => source.value === claim.value);
        const unitCompatible = (source: TemporalQuantity) => source.unit === claim.unit
          || claim.unit === "dia:sin_calificador" && source.unit.startsWith("dia:");
        const reason = !sameAmount.length ? "unsupported_amount"
          : !sameAmount.some(unitCompatible) ? "unsupported_unit"
            : "incompatible_condition_or_exception";
        findings.push({ article: pair.article, unit: claim.unit, reason });
      }
  }
  if (documentedTemporalBoundaryIsMisstated(answer, question, chunks)) findings.push({ reason: "documented_temporal_boundary_misstated" });
  if (documentedContinuousPeriodConditionIsContradicted(answer, question, chunks)) findings.push({ reason: "documented_continuity_condition_contradicted" });
  if (omitsDocumentedContinuousPeriodCondition(answer, question, chunks)) findings.push({ reason: "documented_continuity_condition_omitted" });
  return findings.slice(0, 12);
}

function normativePairForQuantity(sentence: string, claim: TemporalQuantity, pairs: NormArticleAssociation[], fallback: NormArticleAssociation | null): NormArticleAssociation | null {
  const normalized = normalizeQuantityText(sentence);
  const references = Array.from(normalized.matchAll(/\b(?:articulos?|arts?)\.?\s*(\d+)\b/g))
    .filter((match) => (match.index || 0) < claim.start);
  let attributed: NormArticleAssociation | null = null;
  for (let index = 0; index < references.length; index += 1) {
    const reference = references[index];
    const article = reference[1];
    const pairChoices = pairs.filter((pair) => pair.article === article);
    if (pairChoices.length !== 1) continue;
    const end = Math.min(references[index + 1]?.index ?? claim.start, claim.start);
    const start = (reference.index || 0) + reference[0].length;
    const attributionScope = normalized.slice(start, end);
    if (/\b(?:establece|establecen|dispone|disponen|indica|indican|concede|conceden|otorga|otorgan|reconoce|reconocen|regula|regulan|prev[eé]|fija|fijan|determina|determinan)\b/.test(attributionScope)) {
      attributed = pairChoices[0];
    }
  }
  if (attributed) return attributed;
  if (pairs.length === 1) return pairs[0];
  return fallback;
}

function quantityIsExplicitlyUserProvided(claim: TemporalQuantity, question: string): boolean {
  const supplied = temporalQuantityMentions(question).some((quantity) => quantity.value === claim.value && quantity.unit === claim.unit);
  const context = normalizeStructuredEvidence(claim.clause);
  const normativeAttribution = /\b(?:el articulo|la norma|el decreto|la ley)\b.{0,100}\b(?:establece|dispone|concede|conceden|otorga|otorgan|exige|preve|permite|reconoce|fija|determina|autoriza|corresponde|garantiza|restringe)\b/.test(context);
  return supplied && /\b(?:en tu caso|segun indicas|como indicas|mencionas|señalas|senalas|hace|pasaron|transcurrieron|llevas|agotaste|utilizaste|usaste|consumiste|ya utilizaste|ya usaste|ya consumiste)\b/.test(context)
    && !normativeAttribution;
}

function hasUnparsedTemporalQuantity(sentence: string): boolean {
  const normalized = normalizeQuantityText(sentence);
  const parsedStarts = new Set(temporalQuantityMentions(sentence).map((claim) => claim.start));
  const cardinal = Object.keys(spanishCardinals).join("|");
  const words = `(?:${cardinal})(?:\\s+(?:y\\s+)?(?:${cardinal})){0,2}`;
  const number = `(?:\\d+|${words})(?:\\s*\\(\\s*(?:\\d+|${words})\\s*\\))?`;
  const candidate = new RegExp(`\\b${number}\\s*(dias?(?:\\s+(?:corridos|habiles|laborables|calendario))?|mes(?:es)?|anos?|semanas?|horas?|minutos?)\\b`, "g");
  return Array.from(normalized.matchAll(candidate)).some((match) => !parsedStarts.has(match.index || 0));
}

function quantityIsGroundedRemainingCalculation(claim: TemporalQuantity, sentence: string, question: string,
  pair: NormArticleAssociation, chunks: LocalChunk[]): boolean {
  const answerText = normalizeText(sentence);
  const queryText = normalizeText(question);
  if (!/\b(?:restan|restante|faltan|por cumplir|pendiente)\b/.test(answerText)
    || !/\b(?:reintegro|reincorpor)\w*/.test(`${answerText} ${queryText}`)
    || /\b(?:periodos? discontinu|sin haber hecho uso|sin uso)\b/.test(answerText)) return false;
  const queryAmounts = temporalQuantityMentions(question).filter((amount) => amount.unit === claim.unit);
  if (!queryAmounts.length) return false;
  const sentenceAmounts = temporalQuantityMentions(sentence).filter((amount) => amount.unit === claim.unit);
  if (!sentenceAmounts.some((amount) => amount.value === claim.value)) return false;
  const userValues = new Set(queryAmounts.map((amount) => amount.value));
  const scenario = `${queryText} ${answerText}`;
  const exhaustionScenario = /\b(?:agot\w*|termino maximo|plazo maximo|utilic\w*\s+(?:toda|todo|completa|completo)|consum\w*\s+(?:toda|todo|completa|completo))\b/.test(scenario);
  const reintegrationScenario = /\b(?:reinteg\w*|reincorpor\w*)/.test(scenario);
  const discontinuousScenario = /\bperiodos? discontinu\w*/.test(scenario);
  const noUseScenario = /\b(?:sin haber hecho uso|sin uso|no medie.{0,50}uso)\b/.test(scenario);
  if (discontinuousScenario || noUseScenario || !exhaustionScenario || !reintegrationScenario) return false;
  const sourceText = chunks.filter((chunk) => chunk.kind === "articulo" && chunkMatchesNormativeArticle(chunk, pair.norm, pair.article)
    && !exactArticleControlNotice(chunk, pair.article)).flatMap((chunk) => {
      const content = getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text;
      return temporalQuantityMentions(extractVerbatimArticleContent(chunk, pair.article) || content);
    });
  const applicableLegalAmounts = sourceText.filter((legalAmount) => legalAmount.unit === claim.unit
    && legalAmount.value > claim.value
    && userValues.has(legalAmount.value - claim.value)
    && /\b(?:reinteg\w*|reincorpor\w*)/.test(legalAmount.clause)
    && /\b(?:agot\w*|termino maximo|plazo maximo)\b/.test(legalAmount.clause)
    && !/\bperiodos? discontinu\w*|sin haber hecho uso|sin uso\b/.test(legalAmount.clause)
    && normativeArticleSupportsQuantity(legalAmount, pair, chunks));
  return applicableLegalAmounts.length === 1;
}

function citedNumericClaimsAreSupported(answer: string, chunks: LocalChunk[], question = "", multipleChoiceQuestion = false): boolean {
  const queryPairs = extractNormArticleAssociations(question);
  const singleQueryPair = queryPairs.length === 1 ? queryPairs[0] : null;
  const questionHasMultipleChoiceOptions = multipleChoiceQuestion || (question.match(/(?:^|\s)[A-E][.)]\s/g) || []).length >= 2;
  let currentParagraph = -1;
  let activePairs: NormArticleAssociation[] = [];
  if (documentedTemporalBoundaryIsMisstated(answer, question, chunks)
    || documentedContinuousPeriodConditionIsContradicted(answer, question, chunks)
    || omitsDocumentedContinuousPeriodCondition(answer, question, chunks)) return false;
  for (const { paragraphIndex, sentence, startsListItem } of numericValidationSegments(answer)) {
      if (paragraphIndex !== currentParagraph) {
        currentParagraph = paragraphIndex;
        activePairs = singleQueryPair ? [singleQueryPair] : [];
      }
      if (startsListItem) activePairs = singleQueryPair ? [singleQueryPair] : [];
      const sentencePairs = extractNormArticleAssociations(sentence);
      const articleNumbers = extractCitedArticleRefs(sentence);
      if (sentencePairs.length) activePairs = sentencePairs;
      else if (parseNormativeReferences(sentence).length) activePairs = [];
      else if (articleNumbers.length && (activePairs.length || singleQueryPair)) {
        const norm = activePairs[0]?.norm || singleQueryPair!.norm;
        activePairs = articleNumbers.map((article) => ({ norm, article }));
      }
      // Reconciled answer choices are alternatives being evaluated, not
      // assertions that every listed option is legally true. Their selected
      // labels and supporting evidence are checked by the multiple-choice
      // validator; keep numeric-claim validation on the explanatory prose.
      if (questionHasMultipleChoiceOptions && /(?:^|\s)[A-E][).]\s/.test(sentence)) continue;
      const claims = temporalQuantityMentions(sentence);
      const normalizedSentence = normalizeText(sentence);
      const hasNormativeAttribution = /\b(?:articulo|norma|decreto|ley)\b.{0,100}\b(?:establece|dispone|indica|concede|otorga|reconoce|regula|prev[eé]|fija|determina)\b/.test(normalizedSentence);
      if (hasUnparsedTemporalQuantity(sentence) && (activePairs.length || sentencePairs.length || hasNormativeAttribution)) return false;
      for (const claim of claims) {
        const explicitlyUserProvided = quantityIsExplicitlyUserProvided(claim, question);
        if (explicitlyUserProvided) continue;
        const targetPair = normativePairForQuantity(sentence, claim, activePairs, singleQueryPair);
        if (!targetPair) {
          // A number in an option, example, or other non-normative sentence is
          // not a legal claim merely because the response discusses a norm.
          // Explicitly attributed legal quantities remain fail-closed.
          if (hasNormativeAttribution) return false;
          continue;
        }
        const directSupported = normativeArticleSupportsQuantity(claim, targetPair, chunks);
        const derivedSupported = !directSupported
          && quantityIsGroundedRemainingCalculation(claim, sentence, question, targetPair, chunks);
        if (!directSupported && !derivedSupported) return false;
      }
  }
  return true;
}

function mainEvidenceFailure(answer: string, question: string, targets: RequestedNormativeTarget[], chunks: LocalChunk[], multipleChoiceQuestion = false): string | null {
  if (multipleChoiceQuestion || !targets.length || !isNormativeInterpretationRequest(question)) return null;
  const normalizedAnswer = normalizeText(answer);
  for (const { article } of targets) {
    const escaped = article.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const denial = new RegExp(`(?:no\\s+(?:dispongo|cuento|tengo|encuentro|aparece|figura|esta disponible)|no se (?:incluye|encuentra|aporta)|no puedo confirmar)[^.!?\\n]{0,100}\\bart(?:i|í)culo\\s*${escaped}(?!\\d)|\\bart(?:i|í)culo\\s*${escaped}(?!\\d)[^.!?\\n]{0,100}(?:no\\s+(?:dispongo|cuento|tengo|encuentro|aparece|figura|esta disponible)|no se (?:incluye|encuentra|aporta))`);
    if (denial.test(normalizedAnswer)) return "main_article_availability_denied";
  }
  const answerArticles = extractCitedArticleRefs(answer);
  if (targets.some(({ article }) => !answerArticles.includes(article))) return "main_disposition_replaced_by_complement";

  const stop = new Set<string>(["articulo", "articulos", "decreto", "acuerdo", "ley", "norma", "establece", "dispone", "indica", "puede", "debe", "sera", "seran", "para", "por", "con", "sin", "entre", "como", "cuando", "donde", "desde", "hasta", "este", "esta", "estos", "estas", "que", "una", "uno", "las", "los", "del", "sus", "toda", "todas", "tiene", "tienen", "hace", "dos", "tres", "cinco", "años", "dias", "meses"]);
  const tokens = (text: string) => normalizeText(text).match(/[a-z0-9]+/g)?.filter((token) => token.length > 3 && !stop.has(token) && !/^\d+$/.test(token)) || [];
  const answerTokens = new Set(tokens(answer));
  const queryTokens = new Set(tokens(question));
  const evidenceTokens = new Set<string>();
  for (const { norm, article } of targets) {
    for (const chunk of chunks) {
      if (chunk.kind !== "articulo" || !chunkMatchesNormativeArticle(chunk, norm, article)) continue;
      if (!chunkMatchesNormativeReference({
        sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
        jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
      }, norm)) continue;
      tokens(chunk.text).forEach((token) => evidenceTokens.add(token));
      tokens(String(chunk.titulo || chunk.descripcion || "")).forEach((token) => evidenceTokens.add(token));
    }
  }
  const queryEvidenceAnchors = [...queryTokens].filter((token) => evidenceTokens.has(token));
  const answerAnchorCount = queryEvidenceAnchors.filter((token) => answerTokens.has(token)).length;
  const answerDocumentAnchorCount = [...answerTokens].filter((token) => evidenceTokens.has(token)).length;
  const hasDispositionOrScopedAbstention = /\b(?:establece|dispone|indica|prev[eé]|concede|reconoce|regula|permite|podra|puede|significa|implica|por eso|por lo tanto|en consecuencia|no puedo determinar|no alcanza la informacion|faltan datos|se necesita conocer|depende de)\b/.test(normalizedAnswer);
  const answerHasSupportedMainQuantity = targets.some((target) => temporalQuantityMentions(answer).some((claim) =>
    normativeArticleSupportsQuantity(claim, { norm: target.norm, article: target.article }, chunks)));
  // Require actual primary-document terms plus an explanatory disposition,
  // unless a quantity has been independently verified against the target article.
  const enoughQueryEvidenceToAssess = queryEvidenceAnchors.length >= 2;
  const enoughMainSpecificity = enoughQueryEvidenceToAssess ? answerAnchorCount >= 2 : answerDocumentAnchorCount >= 2;
  if (!answerHasSupportedMainQuantity && (!enoughMainSpecificity || !hasDispositionOrScopedAbstention)) {
    return "main_disposition_not_substantively_addressed";
  }
  return null;
}

function buildInterpretiveFallbackEvidenceChunks(chunks: LocalChunk[], question: string,
  targets = resolveRequestedNormativeTargets(question, chunks)?.targets || []): LocalChunk[] {
  if (!targets.length) return chunks;
  return targets.map(({ chunk, article }) => {
    const content = extractVerbatimArticleContent(chunk, article)
      || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text;
    const raw = chunk.raw && typeof chunk.raw === "object" && !Array.isArray(chunk.raw)
      ? chunk.raw as Record<string, unknown> : {};
    return { ...chunk, articulo: article, articleRefs: [article], text: content, raw: { ...raw, contenido: content } };
  });
}

function buildInterpretiveFallbackAnswer(chunks: LocalChunk[], question: string): string {
  const targets = resolveRequestedNormativeTargets(question, chunks)?.targets || [];
  if (targets.length > 1) {
    return buildLocalNormativeComparisonFallback(buildInterpretiveFallbackEvidenceChunks(chunks, question, targets));
  }
  const documentary = targets.length
    ? targets.map(({ chunk, article, norm }) => {
        const control = exactArticleControlNotice(chunk, article);
        if (control) return control.respuesta;
        const update = chunk.metadata?.actualizacion as Record<string, unknown> | undefined;
        const status = normalizeText(String(update?.estado || chunk.metadata?.estado_vigencia || ""));
        if (/derogad|sustituid|histor/.test(status)) {
          return `El artículo ${article} de ${norm.kind} ${norm.number}${norm.year ? `/${norm.year}` : ""} figura como ${status}; no lo presento como disposición vigente.${update?.resumen_no_literal ? ` La fuente informa: ${String(update.resumen_no_literal)}` : ""}`;
        }
        const extractNotice = (chunk.raw as any)?.transcripcion_literal === false
          ? "\n\nFuente: extracto documental; no es una transcripción literal completa." : "";
        const literal = extractVerbatimArticleContent(chunk, article)
          || getObjectField(chunk.raw, ["contenido", "content", "texto", "text"]) || chunk.text;
        return `Artículo ${article} del ${chunk.referencia}.\n\n${literal}${extractNotice}`;
      }).join("\n\n---\n\n")
    : buildLocalFallbackAnswer(chunks, question);
  return `No pude validar la interpretación generada. Presento los fragmentos documentales verificados para comparar o interpretar, no una conclusión personalizada ni un trámite inferido:\n\n${documentary}`;
}

function normativeArticlePairSupported(answer: string, chunks: LocalChunk[], norm: ReturnType<typeof parseNormativeReferences>[number], article: string): boolean {
  return chunks.some((chunk) => chunkMatchesNormativeArticle(chunk, norm, article)
    || (answerFramesAsDocumentedHeadingDiscrepancy(answer, article) && chunkExplainsNumberedHeadingDiscrepancy(chunk, article, norm)));
}

function chunkExplainsNumberedHeadingDiscrepancy(chunk: LocalChunk, article: string,
  expectedOriginalNorm?: ReturnType<typeof parseNormativeReferences>[number]): boolean {
  if (chunk.kind !== "articulo" || !chunk.metadata?.norma_modificatoria || !chunk.metadata?.articulo_modificatorio) return false;
  const originalNorm = parseNormativeReferences(String(chunk.metadata.documento || chunk.norma || ""))[0];
  if (!originalNorm) return false;
  const identity = { sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia,
    norm: chunk.norma || chunk.referencia, jurisdiction: String(chunk.metadata?.jurisdiccion || ""),
    metadata: chunk.metadata, text: chunk.text };
  const expectedRoleNorm = expectedOriginalNorm || originalNorm;
  if ((expectedOriginalNorm && !chunkMatchesNormativeReference(identity, expectedOriginalNorm))
    || chunkNormativeReferenceRole(identity, expectedRoleNorm) !== "original") return false;
  const documentedText = normalizeText(String((chunk.raw as any)?.contenido || chunk.text || ""));
  const articlePattern = new RegExp(`(?:encabezado|redaccion publicada|discrepancia)[^.]{0,180}articulo\\s*${article}(?!\\d)`);
  return articlePattern.test(documentedText) && /articulo\s*\d+/.test(documentedText);
}

function answerFramesAsDocumentedHeadingDiscrepancy(answer: string, article: string): boolean {
  const normalized = normalizeText(answer);
  const articlePattern = new RegExp(`(?:encabezado|redaccion publicada|discrepancia)[^.\\n]{0,180}articulo\\s*${article}(?!\\d)[^.\\n]{0,180}(?:no atribuye|no corresponde|no es el articulo modificado|no identifica como articulo modificado)[^.\\n]*`, "g");
  const frames = Array.from(normalized.matchAll(articlePattern), (match) => match[0]);
  if (!frames.length) return false;
  const remaining = frames.reduce((text, frame) => text.replace(frame, " "), normalized);
  return !new RegExp(`\\b(?:articulo|art)\\.?\\s*${article}(?!\\d)`).test(remaining);
}

function getUnsupportedCitationDiagnostics(answer: string, chunks: LocalChunk[], question = ""): Record<string, unknown> {
  const availableArticles = getAvailableArticleNumbers(chunks);
  const articleRefs = extractCitedArticleRefs(answer).filter((article) => !citedArticleNumberSupported(answer, chunks, article, availableArticles))
    .slice(0, 8).map((article) => ({ article, reason: "article_number_not_supported_by_retrieved_context" }));
  const norms = parseNormativeReferences(answer).filter((norm) => !chunks.some((chunk) => chunkMatchesNormativeReference({
    sourceId: chunk.sourceId || chunk.filename, source: chunk.referencia, norm: chunk.norma || chunk.referencia,
    jurisdiction: String(chunk.metadata?.jurisdiccion || ""), metadata: chunk.metadata, text: chunk.text,
  }, norm))).slice(0, 8).map((norm) => ({ kind: norm.kind, qualifier: norm.qualifier || null, number: norm.number,
    year: norm.year || null, jurisdiction: norm.jurisdiction || null, reason: "normative_identity_not_supported_by_retrieved_context" }));
  const articlePairs = extractNormArticleAssociations(answer).filter(({ norm, article }) => !normativeArticlePairSupported(answer, chunks, norm, article))
    .slice(0, 8).map(({ norm, article }) => ({ norm: { kind: norm.kind, qualifier: norm.qualifier || null,
      number: norm.number, year: norm.year || null }, article, reason: "norm_article_pair_not_supported_by_retrieved_context" }));
  return {
    reason: "one_or_more_cited_references_failed_validation",
    unsupported_article_numbers: articleRefs,
    unsupported_normative_identities: norms,
    unsupported_norm_article_pairs: articlePairs,
    unsupported_numeric_claims: question ? numericClaimDiagnostics(answer, question, chunks) : [],
    main_evidence_failure: question ? mainEvidenceFailure(answer, question, resolveRequestedNormativeTargets(question, chunks)?.targets || [], chunks,
      parseQuestionStructure(question).options.length > 0) : null,
  };
}

function responseCacheKey(
  dominio: DominioBackend,
  pregunta: string
): string {
  return `${cachedChunksVersion}|${dominio}|${normalizeText(pregunta)}`;
}

function getCachedResponse(key: string): ChatbotWorkflowOutput | null {
  const cached = responseCache.get(key);
  if (!cached) return null;

  if (cached.expiresAt <= workflowNow()) {
    responseCache.delete(key);
    return null;
  }

  responseCache.delete(key);
  responseCache.set(key, cached);
  console.log("[chatbot] response_cache_hit");
  return cached.response;
}

function setCachedResponse(key: string, response: ChatbotWorkflowOutput): void {
  responseCache.delete(key);
  responseCache.set(key, {
    expiresAt: workflowNow() + RESPONSE_CACHE_TTL_MS,
    response,
  });

  while (responseCache.size > RESPONSE_CACHE_MAX_ENTRIES) {
    const oldestKey = responseCache.keys().next().value;
    if (!oldestKey) break;
    responseCache.delete(oldestKey);
  }
}

function chunksForSearch(chunks: LocalChunk[]): LocalChunk[] {
  return chunks.slice(0, 8);
}

function buildOutput(params: {
  ok: boolean;
  tipo: string;
  origen: string;
  dominio: DominioBackend;
  consulta: string;
  respuesta: string;
  chunks: LocalChunk[];
  referenciasAdicionales?: string[];
  asesoramientoGremial?: BackendServiceContact;
  error?: string;
}): ChatbotWorkflowOutput {
  const referencias = Array.from(
    new Set([
      ...params.chunks.map((chunk) => {
        const record = chunk.dominio === "nomenclador" ? getNomenclatorRecord(chunk) : null;
        return `${chunk.referencia}${record?.id ? ` — Registro ${record.id}` : ""}`;
      }),
      ...(params.referenciasAdicionales || []),
    ].filter(Boolean))
  );

  return {
    ok: params.ok,
    tipo: params.tipo,
    dominio: params.dominio,
    origen: params.origen,
    consulta: params.consulta,
    consultaNormalizada: params.consulta,
    respuesta: params.respuesta,
    articulos: toArticulos(params.chunks),
    referencias,
    busqueda: toSearchHits(
      chunksForSearch(params.chunks),
      params.consulta,
      params.dominio
    ),
    conversationId: null,
    asesoramientoGremial: params.asesoramientoGremial,
    error: params.error,
  };
}

export async function runGroqWorkflow(
  input: ChatbotQueryInput
): Promise<ChatbotWorkflowOutput> {
  const workflowStartedAt = Date.now();
  const parsedQuestion = parseQuestionStructure(input.pregunta);
  const questionIntent = parsedQuestion.main;
  const contextIntent = input.contextoConversacional ? parseQuestionStructure(input.contextoConversacional).main : "";
  const intentQuestionEffective = [questionIntent, contextIntent && `Contexto conversacional previo: ${truncateText(contextIntent, 1200)}`]
    .filter(Boolean).join("\n");
  const preguntaEfectiva = input.contextoConversacional
    ? `${input.pregunta}\nContexto conversacional previo del mismo usuario: ${truncateText(input.contextoConversacional, 1200)}`
    : input.pregunta;
  const explicitNormInQuestion = parseNormativeReferences(questionIntent).length > 0;
  if (explicitNormInQuestion && cachedManifestSources.length === 0) {
    try { await getSourceConfigs(); } catch { /* la ruta normal devolverá la limitación documental si el manifiesto no está disponible */ }
  }
  const asksSingleArticle = /\b(?:art(?:i|í)culo|art)\.?\s*\d+\b/i.test(questionIntent) && !explicitNormInQuestion;
  const preliminaryDomain = classifyDomain(intentQuestionEffective, input.dominio);
  if (asksSingleArticle && !input.contextoConversacional && preliminaryDomain === "general") {
    return buildOutput({ ok: true, tipo: "aclaracion", origen: "local_rag", dominio: input.dominio || "general", consulta: input.pregunta,
      respuesta: "¿De qué norma querés consultar ese artículo? Hay varias normas documentales con artículos de igual numeración; indicá la ley o decreto para evitar una respuesta ambigua.", chunks: [] });
  }
  const dominio = explicitNormInQuestion
    ? classifyDomain(questionIntent, input.dominio)
    : classifyDomain(intentQuestionEffective, input.dominio);
  console.log("[chatbot] request_start", { dominio, conversationContext: Boolean(input.contextoConversacional) });

  if (isStandaloneGreeting(questionIntent)) {
    return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio: "general", consulta: input.pregunta,
      respuesta: "¡Hola! ¿En qué puedo ayudarte?", chunks: [] });
  }

  if (isGenericTeacherQuestion(questionIntent)) {
    return buildOutput({
      ok: true,
      tipo: "sin_resultados",
      origen: "local_rag",
      dominio,
      consulta: input.pregunta,
      respuesta:
        "Necesito que especifiques qué querés consultar sobre el docente. Por ejemplo: licencia, estatuto, coberturas, docente suplente, docente interino, titularidad, cabecera cero o funciones del cargo.",
      chunks: [],
    });
  }

  if (isIncompleteTeacherComparisonQuestion(questionIntent)) {
    return buildOutput({
      ok: true,
      tipo: "sin_resultados",
      origen: "local_rag",
      dominio: "coberturas",
      consulta: input.pregunta,
      respuesta:
        "Necesito que completes la consulta. ¿Querés comparar docente suplente con docente interino, docente titular u otra situación de revista?",
      chunks: [],
    });
  }

  if (isMedicalLicenseAfterAppointmentQuestion(questionIntent)) {
    return buildOutput({
      ok: true,
      tipo: "sin_resultados",
      origen: "local_rag",
      dominio: "licencias",
      consulta: input.pregunta,
      respuesta:
        "No encontré en los fragmentos cargados una regla que establezca una cantidad mínima de días desde haber optado, tomado o sido designado en un cargo para solicitar licencia médica. La base sí contiene licencias médicas o de salud, como corto tratamiento, largo tratamiento y accidentes o enfermedades profesionales, pero no se encontró un plazo específico vinculado a la fecha de opción o designación del cargo. Fuente consultada: Decreto Acuerdo Nº 1092/2015 – Régimen de Licencias Docentes.",
      chunks: [],
    });
  }

  if (dominio === "licencias" && isAmbiguousParticularLicenseQuestion(questionIntent)) {
    return buildOutput({ ok: true, tipo: "aclaracion", origen: "local_rag", dominio,
      consulta: input.pregunta,
      respuesta: "¿Te referís a la licencia por razones particulares del artículo 52 o a la licencia por asuntos particulares del artículo 45? Son figuras distintas y tienen condiciones diferentes.",
      chunks: [] });
  }

  if (dominio === "licencias" && isGenericLicenseQuestion(questionIntent) && extractArticleNumbersFromQuery(questionIntent).length === 0) {
    return buildOutput({
      ok: true,
      tipo: "sin_resultados",
      origen: "local_rag",
      dominio,
      consulta: input.pregunta,
      respuesta:
        "Necesito que especifiques qué tipo de licencia querés consultar. Por ejemplo: maternidad, corto tratamiento, largo tratamiento, grupo familiar, capacitación, superposición horaria, razones climáticas, examen o razones particulares.",
      chunks: [],
    });
  }

  let localDocumentsLoaded = false;
  try {
    const documentos = stripUnverifiedStructuredDataFromChunks(await loadLocalChunks());
    localDocumentsLoaded = true;
    const corpusLimitation = explicitNormativeCorpusLimitation(intentQuestionEffective, documentos);
    if (corpusLimitation) return buildOutput({ ok: true, tipo: "sin_resultados", origen: "local_rag", dominio,
      consulta: input.pregunta, respuesta: corpusLimitation, chunks: [] });
    const cacheKey = responseCacheKey(dominio, preguntaEfectiva);
    const useResponseCache = !input.contextoConversacional;
    const cachedResponse = useResponseCache ? getCachedResponse(cacheKey) : null;

    if (cachedResponse) {
      return cachedResponse;
    }

    const exactArticleResolution = resolveDirectNormativeTextRequest(questionIntent, dominio, documentos, parsedQuestion);
    if (exactArticleResolution) {
      const response = buildOutput({ ok: true, tipo: exactArticleResolution.tipo, origen: "local_rag", dominio,
        consulta: input.pregunta, respuesta: exactArticleResolution.respuesta, chunks: exactArticleResolution.chunks });
      if (useResponseCache) setCachedResponse(cacheKey, response);
      return response;
    }

    const corpusStructuredComparison = buildStructuredDocumentComparison(questionIntent, documentos, parsedQuestion);
    if (corpusStructuredComparison) {
      const answer = corpusStructuredComparison.answer;
      if (!citedArticlesAreSupported(answer, corpusStructuredComparison.chunks)
        || !citedNormsAreSupported(answer, corpusStructuredComparison.chunks)
        || !citedNormArticlePairsAreSupported(answer, corpusStructuredComparison.chunks)) {
        console.warn("[groqWorkflow] structured_comparison_citation_rejected",
          JSON.stringify(getUnsupportedCitationDiagnostics(answer, corpusStructuredComparison.chunks)));
      } else {
      const response = buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio,
          consulta: input.pregunta, respuesta: answer, chunks: corpusStructuredComparison.chunks });
      if (useResponseCache) setCachedResponse(cacheKey, response);
      return response;
      }
    }

    const requestedPrimaryResolution = isNormativeInterpretationRequest(questionIntent)
      && extractNormArticleAssociations(questionIntent).length > 0
      ? resolveRequestedNormativeTargets(questionIntent, documentos) : null;
    if (requestedPrimaryResolution?.clarification) {
      return buildOutput({ ok: true, tipo: "aclaracion", origen: "local_rag", dominio,
        consulta: input.pregunta, respuesta: requestedPrimaryResolution.clarification, chunks: [] });
    }
    if (requestedPrimaryResolution?.targets.length && isNormativeInterpretationRequest(questionIntent)) {
      const controlledTarget = requestedPrimaryResolution.targets.find(({ chunk, article }) => exactArticleControlNotice(chunk, article));
      if (controlledTarget) {
        const notice = exactArticleControlNotice(controlledTarget.chunk, controlledTarget.article)!;
        return buildOutput({ ok: true, tipo: notice.tipo, origen: "local_rag", dominio,
          consulta: input.pregunta, respuesta: notice.respuesta, chunks: [controlledTarget.chunk] });
      }
    }

    const isComplexRetrieval = isComplexRetrievalQuery(intentQuestionEffective);
    const adaptiveMaxResults = input.maxResults ?? (isComplexRetrieval || parsedQuestion.options.length ? 5 : 3);
    const searchInput = { ...input, maxResults: adaptiveMaxResults, pregunta: intentQuestionEffective };
    const focusedSingleArticleContext = shouldFocusSingleNormativeArticleContext(questionIntent, parsedQuestion,
      requestedPrimaryResolution?.targets);
    let retrievedChunks = requestedPrimaryResolution?.targets.length
      ? Array.from(new Map(requestedPrimaryResolution.targets.map(({ chunk }) => [chunk.id, chunk])).values())
      : await searchLocalFragments(searchInput, dominio, documentos, parsedQuestion.optionsText);
    if (requestedPrimaryResolution?.targets.length === 1 && !focusedSingleArticleContext) {
      const primaryIds = new Set(retrievedChunks.map((chunk) => chunk.id));
      const topicalSupplements = await searchLocalFragments(searchInput, dominio, documentos, parsedQuestion.optionsText);
      retrievedChunks = [...retrievedChunks,
        ...topicalSupplements.filter((chunk) => !primaryIds.has(chunk.id)).slice(0, Math.max(0, adaptiveMaxResults - retrievedChunks.length))];
    }
    const chunks = addDocumentedCrossReferenceChunks(questionIntent, retrievedChunks, documentos);
    const resolvedTargets = requestedPrimaryResolution?.targets || [];
    const primaryChunkIds = new Set(resolvedTargets.map(({ chunk }) => chunk.id));
    console.log("[chatbot] retrieval_complete", { dominio, motor: "local_rag", fragmentos: chunks.length,
      principalesSolicitados: resolvedTargets.map(({ norm, article }) => ({ identidad: normativeIdentityKey(norm), articulo: article })),
      principalesRecuperados: chunks.filter((chunk) => primaryChunkIds.has(chunk.id)).map((chunk) => ({ sourceId: chunk.sourceId, articulo: chunk.articulo })),
      complementarios: chunks.filter((chunk) => !primaryChunkIds.has(chunk.id)).map((chunk) => ({ sourceId: chunk.sourceId, articulo: chunk.articulo, kind: chunk.kind })),
      corpusFingerprint: cachedChunksVersion.slice(0, 12), duracionMs: Date.now() - workflowStartedAt });

    const normalizedLocalQuery = normalizeText(questionIntent);
    const authorityAnswer = dominio === "licencias" ? buildDocumentedLicenseAuthorityAnswer(questionIntent, documentos) : null;
    if (authorityAnswer) {
      const article = extractArticleNumbersFromQuery(questionIntent)[0]
        || (/donacion de sangre/.test(normalizedLocalQuery) ? "50" : /violencia de genero/.test(normalizedLocalQuery) ? "26" : "");
      const authorityChunks = documentos.filter((chunk) => chunk.dominio === "licencias"
        && (chunk.kind === "articulo" && articleMatches(chunk, article)
          || chunk.kind === "resumen" && articleMatches(chunk, article)));
      const response = buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio,
        consulta: input.pregunta, respuesta: authorityAnswer, chunks: authorityChunks });
      if (useResponseCache) setCachedResponse(cacheKey, response);
      return response;
    }
    const amendmentAnswer = buildNormativeModificationAnswer(questionIntent, chunks);
    if (amendmentAnswer) {
      const response = buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio,
        consulta: input.pregunta, respuesta: amendmentAnswer.answer, chunks: amendmentAnswer.chunks });
      if (useResponseCache) setCachedResponse(cacheKey, response);
      return response;
    }
    const paternityAnswer = dominio === "licencias" ? buildPaternityAnswer(questionIntent, chunks, parsedQuestion) : null;
    if (paternityAnswer) {
      const response = buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio,
        consulta: input.pregunta, respuesta: paternityAnswer.answer, chunks: [paternityAnswer.chunk] });
      if (useResponseCache) setCachedResponse(cacheKey, response);
      return response;
    }
    const comparesParticularLeaveTypes = dominio === "licencias"
      && /razones particulares/.test(normalizedLocalQuery)
      && /asuntos particulares/.test(normalizedLocalQuery)
      && /\b(?:compar|diferenc|entre|vs)\w*/.test(normalizedLocalQuery);
    if (comparesParticularLeaveTypes) {
      const article45 = chunks.find((chunk) => chunk.kind === "articulo" && articleMatches(chunk, "45"));
      const article52 = chunks.find((chunk) => chunk.kind === "articulo" && articleMatches(chunk, "52"));
      if (article45 && article52 && article45.sourceId === article52.sourceId) {
        const textOf = (chunk: LocalChunk) => {
          const full = buildVerbatimArticleAnswer(chunk);
          const separator = full.indexOf("\n\n");
          return separator >= 0 ? full.slice(separator + 2) : full;
        };
        return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio, consulta: input.pregunta,
          respuesta: ["Comparación documental: los artículos regulan figuras distintas. A continuación se reproducen sus condiciones expresas, sin inferir requisitos adicionales.",
            `Asuntos particulares — artículo 45:\n${textOf(article45)}`,
            `Razones particulares — artículo 52:\n${textOf(article52)}`].join("\n\n"), chunks: [article45, article52] });
      }
    }

    const queryArticles = extractArticleNumbersFromQuery(questionIntent);
    const asksExactMobilityArticleSix = dominio === "coberturas"
      && /\b533(?:\s*\/\s*|\s+)2021\b/.test(normalizedLocalQuery)
      && /\bque establece\b/.test(normalizedLocalQuery)
      && queryArticles.length === 1 && queryArticles[0] === "6";
    const asksAutomaticSubstituteChange = dominio === "coberturas"
      && /533/.test(normalizedLocalQuery)
      && /cambio automatico|primer docente suplente|a quien corresponde/.test(normalizedLocalQuery);
    if (asksExactMobilityArticleSix || asksAutomaticSubstituteChange) {
      const mobilityArticle = chunks.find((chunk) => chunk.kind === "articulo" && articleMatches(chunk, "6")
        && /533/.test(normalizeText(`${chunk.sourceId} ${chunk.referencia} ${chunk.norma || ""} ${chunk.text}`)));
      if (mobilityArticle) {
        return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio, consulta: input.pregunta,
          respuesta: buildVerbatimArticleAnswer(mobilityArticle), chunks: [mobilityArticle] });
      }
    }

    if (dominio === "nomenclador") {
      const resolved = resolveNomenclatorQuery(questionIntent, documentos);
      if (resolved) {
        const response = buildOutput({ ok: true, tipo: resolved.clarification ? "aclaracion" : "respuesta_local",
          origen: "local_rag", dominio, consulta: input.pregunta, respuesta: resolved.answer, chunks: resolved.chunks });
        return response;
      }
    }

    const requestedArticles = extractArticleNumbersFromQuery(questionIntent);
    const requestedArticle = requestedArticles.length === 1 ? requestedArticles[0] : null;
    const asksPrivateDecree = /3387/.test(normalizeText(questionIntent));
    const missingControlChunk = asksPrivateDecree && requestedArticle && documentos.find((chunk) => {
      const control: any = chunk.metadata?.control_documental;
      const refs = Array.isArray(control?.articulos_faltantes) ? control.articulos_faltantes.map(String) : [];
      return refs.includes(requestedArticle) && /3387/.test(normalizeText(`${chunk.referencia} ${chunk.filename}`));
    });
    if (missingControlChunk) {
      return buildOutput({ ok: true, tipo: "sin_resultados", origen: "local_rag", dominio, consulta: input.pregunta,
        respuesta: `El artículo ${requestedArticle} del Decreto-Ley 3387 no está disponible en la fuente documental. El control de integridad indica que los artículos 33 a 75 están ausentes y que no deben completarse por inferencia.`, chunks: [missingControlChunk] });
    }

    if (requestedArticles.length > 1) {
      const coveredArticles = new Set(chunks.filter((chunk) => chunk.kind === "articulo")
        .flatMap((chunk) => requestedArticles.filter((article) => articleMatches(chunk, article))));
      const missingArticles = requestedArticles.filter((article) => !coveredArticles.has(article));
      if (missingArticles.length) {
        return buildOutput({ ok: true, tipo: "sin_resultados", origen: "local_rag", dominio, consulta: input.pregunta,
          respuesta: `La documentación activa no contiene todos los artículos solicitados (${missingArticles.join(", ")}). No voy a responder la comparación como completa ni completar el texto faltante.`, chunks });
      }
    }

    if (!chunks.length) {
      const questionNumbers = (intentQuestionEffective.match(/\d+/g) || []).map((value) => value.replace(/\D/g, ""));
      const compactQuestionDigits = intentQuestionEffective.replace(/\D/g, "");
      const inactive = cachedInactiveSourceLabels.find((label) => {
        const normalizedLabel = normalizeText(label).replace(/[^a-z0-9 ]/g, " ");
        const nums = normalizedLabel.match(/\d+/g) || [];
        return nums.some((number) => {
          if (number.length < 4) return false;
          if (compactQuestionDigits.includes(number)) return true;
          return questionNumbers.some((asked) => asked.length >= 4 && (asked.includes(number) || number.includes(asked)));
        });
      });
      if (inactive) {
        return buildOutput({ ok: true, tipo: "sin_resultados", origen: "local_rag", dominio, consulta: input.pregunta,
          respuesta: `La norma solicitada figura en el índice documental, pero su fuente está inactiva y no se utiliza para responder. No hay fragmentos habilitados suficientes para informar su contenido.`, chunks: [] });
      }
      const asesoramientoGremial = getAsesoramientoGremialContact(
        documentos
      );

      return buildOutput({
        ok: true,
        tipo: "sin_resultados",
        origen: "local_rag",
        dominio,
        consulta: input.pregunta,
        respuesta: NO_ENCONTRADO,
        chunks: [],
        asesoramientoGremial,
      });
    }

    const nonCurrentChunks = chunks.filter((chunk) => {
      const update: any = chunk.metadata?.actualizacion;
      const status = normalizeText(String(update?.estado || chunk.metadata?.estado_vigencia || ""));
      return requestedArticles.some((article) => articleMatches(chunk, article)) && /derogado|sustituido/.test(status);
    });
    const nonCurrent = requestedArticles.length === 1 ? nonCurrentChunks[0] : undefined;
    if (nonCurrent) {
      const update: any = nonCurrent.metadata?.actualizacion;
      const status = normalizeText(String(update?.estado || nonCurrent.metadata?.estado_vigencia || ""));
      const summary = String(update?.resumen_no_literal || "").trim();
      return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio, consulta: input.pregunta,
        respuesta: `El artículo solicitado se conserva en la fuente como texto histórico y figura como ${status}. No corresponde presentarlo como disposición vigente. ${update?.norma ? `La ficha atribuye esta actualización a ${update.norma}.` : ""} ${summary ? `La fuente incluye este resumen de actualización, no una transcripción oficial: ${summary}` : ""}`.trim(), chunks: [nonCurrent] });
    }
    if (requestedArticles.length > 1 && nonCurrentChunks.length) {
      const notices = nonCurrentChunks.map((chunk) => {
        const update: any = chunk.metadata?.actualizacion;
        const status = normalizeText(String(update?.estado || chunk.metadata?.estado_vigencia || "no verificado"));
        return `Artículo ${chunk.articulo}: figura como ${status}${update?.norma ? ` según ${update.norma}` : ""}.`;
      });
      return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio, consulta: input.pregunta,
        respuesta: `La comparación incluye artículos que la fuente marca como no vigentes; no los presentaré como vigentes ni compararé su texto histórico con disposiciones actuales. ${notices.join(" ")} Consultá por separado los artículos vigentes que quieras analizar.`, chunks: nonCurrentChunks });
    }

    const truncated = requestedArticles.includes("32") && /3387/.test(normalizeText(questionIntent))
      ? chunks.find((chunk) => articleMatches(chunk, "32") && /articulo 32 truncado/.test(normalizeText(String((chunk.metadata?.control_documental as any)?.contenido || ""))))
      : undefined;
    if (truncated) {
      return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio, consulta: input.pregunta,
        respuesta: "La fuente del Decreto-Ley 3387 advierte que el artículo 32 está truncado. El fragmento disponible no es íntegro; no puedo reconstruir el texto faltante. La advertencia es un control documental, no parte del texto normativo.", chunks: [truncated] });
    }

    if (dominio === "servicios") {
      const documented = buildDocumentedServiceAnswer(chunks, questionIntent);
      if (documented) {
        const serviceChunk = documented.chunk;
        const response = buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio,
          consulta: input.pregunta, respuesta: documented.answer, chunks: serviceChunk ? [serviceChunk] : [],
          referenciasAdicionales: serviceChunk ? [serviceChunk.titulo || getObjectField(serviceChunk.raw, ["titulo_articulo", "categoria", "titulo"])].filter((reference): reference is string => Boolean(reference)) : [] });
        if (useResponseCache) setCachedResponse(cacheKey, response);
        return response;
      }
    }

    const requestedArticleForLocalAnswer = extractArticleNumbersFromQuery(questionIntent);
    const mappedLicenseArticle = dominio === "licencias" ? getSpecificLicenseArticle(questionIntent) : null;
    const deterministicLicenseArticle = dominio === "licencias" && !parsedQuestion.options.length
      && ["45", "52"].includes(mappedLicenseArticle || "");
    const literalArticleRequest = /\b(?:texto literal|texto completo|transcrib(?:i|ime)|copi(?:a|ame|a)(?:\s+el)?\s+art[ií]culo)\b/i.test(normalizeText(questionIntent));
    const explicitArticleQuery = deterministicLicenseArticle || (requestedArticleForLocalAnswer.length === 1 && literalArticleRequest &&
      (explicitNormInQuestion || dominio === "licencias"));
    if (explicitArticleQuery) {
      const targetArticle = mappedLicenseArticle || requestedArticleForLocalAnswer[0];
      const exactArticleChunk = chunks.find((chunk) => chunk.kind === "articulo" && targetArticle && articleMatches(chunk, targetArticle));
      if (exactArticleChunk) {
        const response = buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag", dominio,
          consulta: input.pregunta, respuesta: buildVerbatimArticleAnswer(exactArticleChunk), chunks: [exactArticleChunk] });
        if (useResponseCache) setCachedResponse(cacheKey, response);
        return response;
      }
    }

    try {
      const generacionGroq = await askGroq(preguntaEfectiva, dominio, chunks);
      const generationEvidence = generacionGroq.evidenceChunks || chunks;
      const supportedArticles = citedArticlesAreSupported(generacionGroq.text, generationEvidence);
      const supportedNorms = citedNormsAreSupported(generacionGroq.text, generationEvidence);
      const supportedPairs = citedNormArticlePairsAreSupported(generacionGroq.text, generationEvidence);
      const supportedNumericClaims = citedNumericClaimsAreSupported(generacionGroq.text, generationEvidence, intentQuestionEffective, parsedQuestion.options.length > 0);
      const mainEvidenceReason = mainEvidenceFailure(generacionGroq.text, intentQuestionEffective,
        requestedPrimaryResolution?.targets || [], generationEvidence, parsedQuestion.options.length > 0);
      if (!supportedArticles || !supportedNorms || !supportedPairs || !supportedNumericClaims || mainEvidenceReason) {
        const reason = !supportedArticles ? "unsupported_article_reference"
          : !supportedNorms ? "unsupported_normative_identity"
            : !supportedPairs ? "unsupported_normative_article_pair"
              : !supportedNumericClaims ? "unsupported_amount_unit_or_condition"
                : mainEvidenceReason;
        console.warn("[groqWorkflow] unsupported_normative_citation_rejected", JSON.stringify({
          ...getUnsupportedCitationDiagnostics(generacionGroq.text, generationEvidence, intentQuestionEffective), reason,
          validators: { articles: supportedArticles, norms: supportedNorms, articlePairs: supportedPairs,
            numericClaims: supportedNumericClaims, mainEvidence: !mainEvidenceReason },
        }));
        const fallbackChunks = buildInterpretiveFallbackEvidenceChunks(chunks, intentQuestionEffective,
          requestedPrimaryResolution?.targets || []);
        return buildOutput({
          ok: true,
          tipo: "respuesta_local",
          origen: "local_rag_fallback",
          dominio,
          consulta: input.pregunta,
          respuesta: buildInterpretiveFallbackAnswer(chunks, intentQuestionEffective),
          chunks: fallbackChunks,
          error: supportedArticles && supportedNorms && supportedPairs && supportedNumericClaims && mainEvidenceReason
            ? "unsupported_main_evidence_rejected" : "unsupported_normative_citation_rejected",
        });
      }

      const optionCheck = reconcileAnswerOptions(generacionGroq.text, questionIntent, parsedQuestion);
      if (optionCheck.ambiguous) {
        return buildOutput({ ok: true, tipo: "respuesta_local", origen: "local_rag_fallback", dominio,
          consulta: input.pregunta,
          respuesta: "No puedo asociar de manera inequívoca la letra seleccionada con el contenido de las alternativas a partir de la respuesta generada. La documentación se recuperó, pero no voy a atribuir una letra por inferencia; revisá las opciones o precisá cuál comparación querés validar.",
          chunks: generationEvidence, error: "option_mapping_ambiguous" });
      }

      const response = buildOutput({
        ok: true,
        tipo: "respuesta_ia",
        origen: "groq_rag",
        dominio,
        consulta: input.pregunta,
        respuesta: optionCheck.answer,
        chunks: generationEvidence,
      });

      if (useResponseCache) setCachedResponse(cacheKey, response);
      return response;
    } catch (groqError: any) {
      const providerErrorCode = String(groqError?.code || "");
      const fallbackChunks = buildInterpretiveFallbackEvidenceChunks(chunks, intentQuestionEffective,
        requestedPrimaryResolution?.targets || []);
      const localAnswer = providerErrorCode === "context_budget_exceeded"
        ? `El artículo principal completo no cabe en el presupuesto contextual; no recorté su texto ni sus excepciones. Dividí la consulta para conservar el respaldo íntegro.\n\n${buildInterpretiveFallbackAnswer(chunks, intentQuestionEffective)}`
        : requestedPrimaryResolution?.targets.length
          ? buildInterpretiveFallbackAnswer(chunks, intentQuestionEffective)
          : buildLocalFallbackAnswer(chunks, intentQuestionEffective);
      const rateLimit = isRateLimitError(groqError);

      console.warn(
        "[groqWorkflow] provider_unavailable",
        { code: rateLimit ? "provider_rate_limit" : "provider_error" },
      );

      return buildOutput({
        ok: true,
        tipo: "respuesta_local",
        origen: rateLimit ? "local_rag_fallback_429" : "local_rag_fallback",
        dominio,
        consulta: input.pregunta,
        respuesta: localAnswer,
        chunks: fallbackChunks,
        error: rateLimit ? "provider_rate_limit" : providerErrorCode || "provider_error",
      });
    }
  } catch {
    if (!localDocumentsLoaded && cachedSourceLoadStatus.size > 0) {
      const corpusLimitation = explicitNormativeCorpusLimitation(intentQuestionEffective, []);
      if (corpusLimitation) {
        return buildOutput({ ok: true, tipo: "sin_resultados", origen: "local_rag", dominio,
          consulta: input.pregunta, respuesta: corpusLimitation, chunks: [] });
      }
    }
    console.error("[groqWorkflow] workflow_error", {
      code: "workflow_error",
    });

    return buildOutput({
      ok: false,
      tipo: "error",
      origen: "groq_rag",
      dominio,
      consulta: input.pregunta,
      respuesta: SERVICIO_NO_DISPONIBLE,
      chunks: [],
      error: "workflow_error",
    });
  }
}
