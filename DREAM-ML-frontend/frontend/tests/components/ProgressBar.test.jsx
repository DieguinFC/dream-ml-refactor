import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import ProgressBar from '../../src/components/ProgressBar';

describe('ProgressBar', () => {
  it('shows the message and the rounded percentage', () => {
    render(<ProgressBar progress={42.4} message="Cleaning data" />);

    expect(screen.getByText('Cleaning data')).toBeInTheDocument();
    expect(screen.getByText('42%')).toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '42');
  });

  it('hides the percentage when showPercentage is false', () => {
    render(<ProgressBar progress={42} message="Training" showPercentage={false} />);

    expect(screen.getByText('Training')).toBeInTheDocument();
    expect(screen.queryByText('42%')).not.toBeInTheDocument();
  });
});

describe('ProgressBar WebSocket', () => {
  let sockets;

  class FakeWebSocket {
    constructor(url) {
      this.url = url;
      this.close = vi.fn();
      sockets.push(this);
    }
  }

  beforeEach(() => {
    sockets = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  const send = (data) => act(() => sockets[0].onmessage({ data: JSON.stringify(data) }));

  it('opens VITE_WS_URL as a full URL, without adding a second scheme', () => {
    vi.stubEnv('VITE_WS_URL', 'ws://localhost:8000');

    render(<ProgressBar useWebSocket />);

    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toBe('ws://localhost:8000/ws/progreso/');
  });

  it('falls back to ws://localhost:8000 when VITE_WS_URL is not set', () => {
    vi.stubEnv('VITE_WS_URL', '');

    render(<ProgressBar useWebSocket />);

    expect(sockets[0].url).toBe('ws://localhost:8000/ws/progreso/');
  });

  it('does not open a socket when useWebSocket is false', () => {
    render(<ProgressBar progress={10} />);

    expect(sockets).toHaveLength(0);
  });

  it('shows progress for its step and ignores other steps', () => {
    render(<ProgressBar useWebSocket wsStep="eda" />);

    send({ step: 'data_cleaning', progress: 80 });
    expect(screen.queryByText('80%')).not.toBeInTheDocument();

    send({ step: 'eda', progress: 50 });
    expect(screen.getByText('50%')).toBeInTheDocument();
  });

  it('closes the socket on unmount', () => {
    const { unmount } = render(<ProgressBar useWebSocket />);

    unmount();

    expect(sockets[0].close).toHaveBeenCalledTimes(1);
  });
});
