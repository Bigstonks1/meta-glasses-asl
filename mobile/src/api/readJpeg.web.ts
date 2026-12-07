/** Web: the bytes of a bundled or data: JPEG URI, for a WebSocket binary message. */
export async function readJpeg(uri: string): Promise<ArrayBuffer> {
  return (await fetch(uri)).arrayBuffer();
}
