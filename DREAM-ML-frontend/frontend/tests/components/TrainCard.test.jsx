import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import axios from '../../src/utils/axiosConfig';
import { AppContext } from '../../src/AppContext';
import TrainCard from '../../src/components/TrainCard';

vi.mock('../../src/utils/axiosConfig', () => ({
  default: { post: vi.fn() },
}));

const markStepDone = vi.fn();

function Card() {
  const [trainStatus, setTrainStatus] = useState('');
  const [trainInProgress, setTrainInProgress] = useState(false);
  const context = {
    experimentDir: '/experiments/one',
    runId: 'run-1',
    flow: { encodeDone: true, trainDone: false },
    markStepDone,
    trainInProgress,
    setTrainInProgress,
    trainStatus,
    setTrainStatus,
  };
  return (
    <AppContext.Provider value={context}>
      <TrainCard />
    </AppContext.Provider>
  );
}

const trainButton = () => screen.getByRole('button', { name: 'Entrenar Modelo' });
const trials = () => screen.getByLabelText(/n_trials/);
const initialPoints = () => screen.getByLabelText(/n_initial_points/);
const type = (field, value) => fireEvent.change(field, { target: { value } });

// Fills everything training needs and picks Bayesian search with its default settings.
async function renderReadyForBayesian() {
  axios.post.mockResolvedValueOnce({ data: { columns: ['x', 'y'] } });
  const { container } = render(<Card />);

  const file = new File(['x,y'], 'data.csv', { type: 'text/csv' });
  fireEvent.change(container.querySelector('input[type="file"]'), { target: { files: [file] } });
  fireEvent.click(screen.getByRole('button', { name: 'Cargar Variables' }));
  fireEvent.click(await screen.findByRole('radio', { name: 'y' }));
  type(screen.getByPlaceholderText('Introduce un nombre para el modelo'), 'model');
  fireEvent.click(screen.getByRole('radio', { name: /Bayesian Search/ }));
}

const openAdvanced = () =>
  fireEvent.click(screen.getByRole('button', { name: /Configuración Avanzada/ }));

describe('TrainCard Bayesian trials', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    axios.post.mockReset();
    markStepDone.mockReset();
  });

  it('allows training with the default settings', async () => {
    await renderReadyForBayesian();

    expect(trainButton()).toBeEnabled();
    expect(screen.queryByText(/debe ser mayor que n_initial_points/)).not.toBeInTheDocument();
  });

  it.each(['5', '10'])('explains and blocks n_trials %s with 10 initial points', async (value) => {
    await renderReadyForBayesian();

    type(trials(), value);

    // The advanced settings are still closed, so the reason must be visible outside them.
    expect(
      screen.getByText(new RegExp(`n_trials \\(${value}\\) debe ser mayor que n_initial_points \\(10\\)`)),
    ).toBeInTheDocument();
    expect(trainButton()).toBeDisabled();
  });

  it('does not block the other methods because of the Bayesian settings', async () => {
    await renderReadyForBayesian();
    type(trials(), '5');

    fireEvent.click(screen.getByRole('radio', { name: /Random Search/ }));

    expect(trainButton()).toBeEnabled();
  });

  it('lets the initial points be cleared and retyped, and sends them', async () => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    await renderReadyForBayesian();
    type(trials(), '5');
    openAdvanced();

    type(initialPoints(), '');
    expect(initialPoints()).toHaveDisplayValue('');
    expect(screen.getByText(/Indica los puntos iniciales/)).toBeInTheDocument();
    expect(trainButton()).toBeDisabled();

    type(initialPoints(), '3');
    expect(trainButton()).toBeEnabled();

    axios.post.mockResolvedValueOnce({ data: {} });
    fireEvent.click(trainButton());
    await waitFor(() => expect(markStepDone).toHaveBeenCalledWith('trainDone'));
    const [url, form] = axios.post.mock.calls[1];
    expect(url).toBe('/train-model/');
    expect(JSON.parse(form.get('data')).bayesian_config).toMatchObject({
      n_trials: 5,
      n_initial_points: 3,
    });
  });
});
