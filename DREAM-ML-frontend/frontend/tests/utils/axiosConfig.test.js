import { afterEach, describe, expect, it } from 'vitest';
import { AxiosError } from 'axios';
import axiosInstance from '../../src/utils/axiosConfig';

const originalAdapter = axiosInstance.defaults.adapter;

// Replace the network layer, so each test controls what the request returns.
function useAdapter(adapter) {
  axiosInstance.defaults.adapter = adapter;
}

function rejection(promise) {
  return promise.then(
    () => {
      throw new Error('expected the request to fail');
    },
    (error) => error,
  );
}

describe('axiosConfig response interceptor', () => {
  afterEach(() => {
    axiosInstance.defaults.adapter = originalAdapter;
  });

  it('passes successful responses through unchanged', async () => {
    useAdapter((config) => Promise.resolve({ data: { ok: true }, status: 200, statusText: 'OK', headers: {}, config }));

    const response = await axiosInstance.get('/anything/');

    expect(response.status).toBe(200);
    expect(response.data).toEqual({ ok: true });
  });

  it('rejects an error response with an Error that keeps the server status message and the response', async () => {
    useAdapter((config) => {
      const response = { data: { status: 'Archivo inválido' }, status: 400, statusText: 'Bad Request', headers: {}, config };
      return Promise.reject(new AxiosError('Request failed', 'ERR_BAD_REQUEST', config, {}, response));
    });

    const error = await rejection(axiosInstance.post('/upload-csv/'));

    expect(error).toBeInstanceOf(Error);
    expect(error.message).toBe('Archivo inválido');
    expect(error.response.status).toBe(400);
    expect(error.response.data).toEqual({ status: 'Archivo inválido' });
  });

  it('uses the generic message when the error response has no status field', async () => {
    useAdapter((config) => {
      const response = { data: {}, status: 500, statusText: 'Server Error', headers: {}, config };
      return Promise.reject(new AxiosError('Request failed', 'ERR_BAD_RESPONSE', config, {}, response));
    });

    const error = await rejection(axiosInstance.get('/anything/'));

    expect(error).toBeInstanceOf(Error);
    expect(error.message).toBe('Error en la solicitud');
    expect(error.response.status).toBe(500);
  });

  it('rejects with an Error when the server does not answer', async () => {
    useAdapter((config) => Promise.reject(new AxiosError('Network Error', 'ERR_NETWORK', config, {})));

    const error = await rejection(axiosInstance.get('/anything/'));

    expect(error).toBeInstanceOf(Error);
    expect(error.message).toBe('No se recibió respuesta del servidor');
    expect(error.response).toBeUndefined();
  });

  it('rejects with an Error that keeps the message when the request cannot be set up', async () => {
    useAdapter(() => Promise.reject(new Error('Invalid URL')));

    const error = await rejection(axiosInstance.get('/anything/'));

    expect(error).toBeInstanceOf(Error);
    expect(error.message).toBe('Invalid URL');
    expect(error.response).toBeUndefined();
  });
});
