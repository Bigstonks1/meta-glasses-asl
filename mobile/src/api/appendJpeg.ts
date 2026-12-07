import { File } from 'expo-file-system';

/**
 * Native: Expo's global fetch (expo/fetch) serializes FormData parts that are
 * strings or Blob-like objects with bytes(); it rejects React Native's legacy
 * { uri, name, type } parts. expo-file-system's File implements that Blob
 * interface, so the local JPEG is streamed as a file part.
 * Returns the file size in bytes (for latency telemetry).
 */
export async function appendJpeg(form: FormData, field: string, uri: string, name: string): Promise<number | undefined> {
  const file = new File(uri);
  // expo-file-system's File implements Blob at runtime, but its type does not extend Blob.
  // eslint-disable-next-line @typescript-eslint/consistent-type-assertions
  form.append(field, file as unknown as Blob, name);
  return file.size ?? undefined;
}
