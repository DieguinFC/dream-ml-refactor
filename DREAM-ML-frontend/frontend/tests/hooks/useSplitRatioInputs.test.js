import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import useSplitRatioInputs, { formatToComma } from '../../src/hooks/useSplitRatioInputs';

function typeAndBlur(result, name, value) {
  act(() => {
    result.current.handleInputChange(name)({ target: { value } });
  });
  act(() => {
    result.current.handleInputBlur(name)();
  });
}

describe('formatToComma', () => {
  it('formats with two decimals and a comma', () => {
    expect(formatToComma(0.7)).toBe('0,70');
    expect(formatToComma(1)).toBe('1,00');
  });
});

describe('useSplitRatioInputs', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('starts at 0.70 / 0.15 / 0.15 with no validation shown', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    expect(result.current.splitRatios).toEqual({ train: 0.7, val: 0.15, test: 0.15 });
    expect(result.current.inputDisplayValues).toEqual({ train: '0,70', val: '0,15', test: '0,15' });
    expect(result.current.splitRatiosValid).toBe(true);
    expect(result.current.showValidation).toBe(false);
  });

  it('keeps only digits, commas and periods while typing, without changing the ratios', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    act(() => {
      result.current.handleInputChange('train')({ target: { value: '0a,6b' } });
    });

    expect(result.current.inputDisplayValues.train).toBe('0,6');
    expect(result.current.splitRatios.train).toBe(0.7);
  });

  it('parses a comma decimal on blur and reports a wrong sum after the debounce', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    typeAndBlur(result, 'train', '0,6');

    expect(result.current.splitRatios.train).toBe(0.6);
    expect(result.current.inputDisplayValues.train).toBe('0,60');
    expect(result.current.showValidation).toBe(false);

    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(result.current.splitRatiosValid).toBe(false);
    expect(result.current.validationMessage).toBe('La suma debe ser 1,00 (actual: 0,90)');
    expect(result.current.showValidation).toBe(true);
  });

  it('clamps to [0, 1] and rounds to two decimals', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    typeAndBlur(result, 'val', '1.5');
    expect(result.current.splitRatios.val).toBe(1);

    typeAndBlur(result, 'test', '0.123');
    expect(result.current.splitRatios.test).toBe(0.12);
    expect(result.current.inputDisplayValues.test).toBe('0,12');
  });

  it('reverts the display value for empty input or several separators', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    typeAndBlur(result, 'train', '');
    expect(result.current.inputDisplayValues.train).toBe('0,70');

    typeAndBlur(result, 'train', '0,5.5');
    expect(result.current.inputDisplayValues.train).toBe('0,70');
    expect(result.current.splitRatios.train).toBe(0.7);
  });

  it('reverts the display value when the input does not parse', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    typeAndBlur(result, 'val', ',');

    expect(result.current.inputDisplayValues.val).toBe('0,15');
    expect(result.current.splitRatios.val).toBe(0.15);
  });

  it('updates both values from the slider and validates a correct sum', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    act(() => {
      result.current.handleSliderChange('train')(null, 0.6);
    });
    act(() => {
      result.current.handleSliderChange('val')(null, 0.25);
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(result.current.splitRatios).toEqual({ train: 0.6, val: 0.25, test: 0.15 });
    expect(result.current.inputDisplayValues.val).toBe('0,25');
    expect(result.current.splitRatiosValid).toBe(true);
    expect(result.current.validationMessage).toBe('✓ Suma correcta: 1,00');
  });

  it('rejects all zeros', () => {
    const { result } = renderHook(() => useSplitRatioInputs());

    act(() => {
      result.current.handleSliderChange('train')(null, 0);
    });
    act(() => {
      result.current.handleSliderChange('val')(null, 0);
    });
    act(() => {
      result.current.handleSliderChange('test')(null, 0);
    });
    act(() => {
      vi.advanceTimersByTime(500);
    });

    expect(result.current.splitRatiosValid).toBe(false);
    expect(result.current.validationMessage).toBe('Los valores no pueden ser todos ceros');
  });

  it('selects the text on focus and blurs on Enter', () => {
    const { result } = renderHook(() => useSplitRatioInputs());
    const target = { select: vi.fn(), blur: vi.fn() };

    result.current.handleInputFocus('train')({ target });
    result.current.handleInputKeyDown('train')({ key: 'a', target });
    expect(target.blur).not.toHaveBeenCalled();
    result.current.handleInputKeyDown('train')({ key: 'Enter', target });

    expect(target.select).toHaveBeenCalledTimes(1);
    expect(target.blur).toHaveBeenCalledTimes(1);
  });
});
