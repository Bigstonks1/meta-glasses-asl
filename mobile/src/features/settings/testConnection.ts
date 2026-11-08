import { ApiError, createApiClient, getHealth, getModel } from '../../api/client';

export type ConnectionCheck = { ok: boolean; text: string };

/** GET /v1/health, then GET /v1/model, with the address and key as typed (not yet saved). */
export async function testConnection(
  serverUrl: string,
  apiKey: string,
  fetchImpl?: typeof fetch,
): Promise<ConnectionCheck> {
  const client = createApiClient({ baseUrl: serverUrl, apiKey, fetch: fetchImpl });
  const started = Date.now();
  try {
    const health = await getHealth(client);
    const ms = Date.now() - started;
    if (!health.model_loaded) return { ok: false, text: `Connected in ${ms} ms, but the server has no model loaded.` };
    const model = await getModel(client);
    return {
      ok: true,
      text: `Connected in ${ms} ms. Model ${model.model_id}, ${model.num_classes} signs, threshold ${model.confidence_threshold}.`,
    };
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) return { ok: false, text: e.message };
    return { ok: false, text: `Can't reach ${serverUrl}. ${e instanceof Error ? e.message : ''}`.trim() };
  }
}
