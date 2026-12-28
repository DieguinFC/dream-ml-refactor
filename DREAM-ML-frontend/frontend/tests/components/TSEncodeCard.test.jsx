import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import axios from '../../src/utils/axiosConfig';
import { AppContext } from '../../src/AppContext';
import TSEncodeCard from '../../src/components/TSEncodeCard';

vi.mock('../../src/utils/axiosConfig', () => ({
  default: { post: vi.fn() },
}));

const markStepDone = vi.fn();

function Card() {
  const [encodeStatus, setEncodeStatus] = useState('');
  const [encoding, setEncoding] = useState(false);
  const context = {
    experimentDir: '/experiments/one',
    runId: 'run-1',
    flow: { cleaningDone: true, edaDone: true, encodeDone: false },
    markStepDone,
    encodeCardAnalyzeInProgress: false,
    setEncodeCardAnalyzeInProgress: vi.fn(),
    encodeCardEncodeInProgress: encoding,
    setEncodeCardEncodeInProgress: setEncoding,
    encodeStatus,
    setEncodeStatus,
  };
  return (
    <AppContext.Provider value={context}>
      <TSEncodeCard />
    </AppContext.Provider>
  );
}

// Loads the columns, picks the target and sends the encoding, which fails with `error`.
async function encodeWithError(error) {
  axios.post.mockResolvedValueOnce({ data: { columns: ['date', 'x', 'y'] } });
  axios.post.mockRejectedValueOnce(error);
  vi.spyOn(console, 'error').mockImplementation(() => {});
  const { container } = render(<Card />);

  const file = new File(['date,x,y'], 'series.csv', { type: 'text/csv' });
  fireEvent.change(container.querySelector('input[type="file"]'), { target: { files: [file] } });
  fireEvent.click(screen.getByRole('button', { name: /columnas/i }));
  fireEvent.click(await screen.findByRole('radio', { name: 'y' }));
  fireEvent.click(screen.getByRole('button', { name: 'Codificar Dataset' }));
  await waitFor(() => expect(axios.post).toHaveBeenCalledTimes(2));
}

describe('TSEncodeCard', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    axios.post.mockReset();
  });

  it('shows the reason given by the backend and lets the user try again', async () => {
    await encodeWithError({ response: { data: { status: 'Eliminar filas deja huecos' } } });

    expect(await screen.findByText('Eliminar filas deja huecos')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Codificar Dataset' })).toBeEnabled();
    expect(markStepDone).not.toHaveBeenCalled();
  });

  it('keeps the general message when there is no response', async () => {
    await encodeWithError(new Error('Network Error'));

    expect(await screen.findByText('Error al procesar el archivo.')).toBeInTheDocument();
  });
});
