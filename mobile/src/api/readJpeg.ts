import { File } from 'expo-file-system';

/** Native: the bytes of a local JPEG file, for a WebSocket binary message. */
export function readJpeg(uri: string): Promise<ArrayBuffer> {
  return new File(uri).arrayBuffer();
}
