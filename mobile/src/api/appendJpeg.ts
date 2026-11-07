import { File } from 'expo-file-system';

/**
 * Native: React Native's FormData streams a local file when given { uri, name, type }.
 * Returns the file size in bytes when it can be read (for latency telemetry).
 */
export async function appendJpeg(form: FormData, field: string, uri: string, name: string): Promise<number | undefined> {
  form.append(field, { uri, name, type: 'image/jpeg' } as unknown as Blob);
  try {
    return new File(uri).size ?? undefined;
  } catch {
    return undefined;
  }
}
