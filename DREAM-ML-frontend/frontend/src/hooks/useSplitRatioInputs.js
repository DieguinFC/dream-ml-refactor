/*
 * Copyright (C) 2025 Leonardo Espinoza Ortiz <leonardo.espinoza.o@usach.cl>
 *
 * This file is part of DREAM ML.
 *
 * DREAM ML is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * DREAM ML is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with DREAM ML. If not, see <https://www.gnu.org/licenses/>.
 */


import { useState } from "react";

// Utility functions for comma decimal formatting
export const formatToComma = (value) => {
  return value.toFixed(2).replace('.', ',');
};

// Train/validation/test split ratios with free-typing inputs (comma decimals),
// sliders and debounced validation. Shared by TrainCard and TSTrainCard.
const useSplitRatioInputs = () => {
  const [splitRatios, setSplitRatios] = useState({
    train: 0.7,
    val: 0.15,
    test: 0.15,
  });

  // Split ratio validation state
  const [splitRatiosValid, setSplitRatiosValid] = useState(true);
  const [validationMessage, setValidationMessage] = useState("");
  const [showValidation, setShowValidation] = useState(false);
  const [validationTimer, setValidationTimer] = useState(null);

  // Input display values (raw strings for free typing)
  const [inputDisplayValues, setInputDisplayValues] = useState({
    train: "0,70",
    val: "0,15",
    test: "0,15"
  });

  // Validation function for split ratios with debounce
  const validateSplitRatios = (ratios) => {
    // Clear existing timer
    if (validationTimer) {
      clearTimeout(validationTimer);
    }

    // Set new timer for debounced validation
    const timer = setTimeout(() => {
      const sum = Math.round((ratios.train + ratios.val + ratios.test) * 100) / 100;
      const allZeros = ratios.train === 0 && ratios.val === 0 && ratios.test === 0;

      if (allZeros) {
        setSplitRatiosValid(false);
        setValidationMessage("Los valores no pueden ser todos ceros");
        setShowValidation(true);
      } else if (sum !== 1.0) {
        setSplitRatiosValid(false);
        setValidationMessage(`La suma debe ser 1,00 (actual: ${formatToComma(sum)})`);
        setShowValidation(true);
      } else {
        setSplitRatiosValid(true);
        setValidationMessage("✓ Suma correcta: 1,00");
        setShowValidation(true);
      }
    }, 500);

    setValidationTimer(timer);
  };

  // Manejar cambios en las proporciones de división del dataset
  // Handler for input focus (auto-select all text)
  const handleInputFocus = (_name) => (event) => {
    event.target.select();
  };

  // Handler for Enter key press (blur to trigger validation)
  const handleInputKeyDown = (_name) => (event) => {
    if (event.key === 'Enter') {
      event.target.blur(); // Blur triggers handleInputBlur automatically
    }
  };

  // Handler for input changes (free typing with character filtering)
  const handleInputChange = (name) => (event) => {
    const inputValue = event.target.value;

    // Filter: only allow digits, comma, and period
    const filtered = inputValue.replace(/[^0-9.,]/g, '');

    // Update display value only (not splitRatios)
    setInputDisplayValues(prev => ({
      ...prev,
      [name]: filtered
    }));

    // Do NOT update splitRatios
    // Do NOT trigger validation
  };

  // Handler for input blur (validate, parse, clamp, format)
  const handleInputBlur = (name) => () => {
    const inputValue = inputDisplayValues[name];

    // Check for multiple decimal separators
    const commaCount = (inputValue.match(/,/g) || []).length;
    const periodCount = (inputValue.match(/\./g) || []).length;
    const hasMultipleSeparators = (commaCount + periodCount) > 1;

    // If invalid format, revert to previous value
    if (hasMultipleSeparators || inputValue.trim() === '') {
      setInputDisplayValues(prev => ({
        ...prev,
        [name]: formatToComma(splitRatios[name])
      }));
      return;
    }

    // Parse value (convert comma to period)
    const normalized = inputValue.replace(',', '.');
    const parsed = Number.parseFloat(normalized);

    // If parsing failed, revert to previous value
    if (Number.isNaN(parsed)) {
      setInputDisplayValues(prev => ({
        ...prev,
        [name]: formatToComma(splitRatios[name])
      }));
      return;
    }

    // Clamp to [0, 1] and round to 2 decimals
    const clampedValue = Math.max(0, Math.min(1, parsed));
    const roundedValue = Math.round(clampedValue * 100) / 100;

    // Update numeric state
    const newRatios = { ...splitRatios, [name]: roundedValue };
    setSplitRatios(newRatios);

    // Update display state with formatted value
    setInputDisplayValues(prev => ({
      ...prev,
      [name]: formatToComma(roundedValue)
    }));

    // Trigger validation
    validateSplitRatios(newRatios);
  };

  // Handler for slider changes (update both numeric and display states)
  const handleSliderChange = (name) => (event, newValue) => {
    // Update numeric state
    const newRatios = { ...splitRatios, [name]: newValue };
    setSplitRatios(newRatios);

    // Update display state with formatted value immediately
    setInputDisplayValues(prev => ({
      ...prev,
      [name]: formatToComma(newValue)
    }));

    // Trigger validation
    validateSplitRatios(newRatios);
  };

  return {
    splitRatios,
    splitRatiosValid,
    validationMessage,
    showValidation,
    inputDisplayValues,
    handleInputFocus,
    handleInputKeyDown,
    handleInputChange,
    handleInputBlur,
    handleSliderChange,
  };
};

export default useSplitRatioInputs;
