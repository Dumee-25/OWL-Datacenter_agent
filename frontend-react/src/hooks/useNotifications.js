import { useState, useEffect, useCallback } from 'react';

export function useNotifications() {
  const [isMuted, setIsMuted] = useState(() => {
    return localStorage.getItem('isMuted') === 'true';
  });
  const [permission, setPermission] = useState(() => {
    return typeof Notification !== 'undefined' ? Notification.permission : 'default';
  });

  useEffect(() => {
    localStorage.setItem('isMuted', isMuted);
  }, [isMuted]);

  const requestPermission = useCallback(async () => {
    if (typeof Notification === 'undefined') return 'default';
    if (Notification.permission === 'default') {
      const perm = await Notification.requestPermission();
      setPermission(perm);
      return perm;
    }
    return Notification.permission;
  }, []);

  const playAlertSound = useCallback((severity) => {
    if (isMuted) return;
    try {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (!AudioContext) return;
      const ctx = new AudioContext();

      const playBeep = (freq, duration, startTime) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);

        osc.frequency.setValueAtTime(freq, startTime);
        gain.gain.setValueAtTime(0.15, startTime);
        gain.gain.exponentialRampToValueAtTime(0.01, startTime + duration);

        osc.start(startTime);
        osc.stop(startTime + duration);
      };

      const now = ctx.currentTime;
      if (severity === 1) {
        // Single low beep
        playBeep(440, 0.25, now);
      } else if (severity === 2) {
        // Double medium beep
        playBeep(660, 0.15, now);
        playBeep(660, 0.15, now + 0.2);
      } else if (severity >= 3) {
        // Triple high beep
        playBeep(880, 0.12, now);
        playBeep(880, 0.12, now + 0.15);
        playBeep(880, 0.12, now + 0.3);
      }
    } catch (e) {
      console.error("Web Audio failed:", e);
    }
  }, [isMuted]);

  const sendNotification = useCallback((title, body, severity) => {
    if (typeof Notification === 'undefined' || Notification.permission !== 'granted') {
      return;
    }
    
    const options = {
      body,
      tag: 'owl-alert-' + severity,
      renotify: true,
      requireInteraction: severity >= 3
    };

    try {
      new Notification(title, options);
    } catch (e) {
      console.error("Browser notification failed:", e);
    }
  }, []);

  const notify = useCallback((title, body, severity) => {
    sendNotification(title, body, severity);
    playAlertSound(severity);
  }, [sendNotification, playAlertSound]);

  const toggleMute = useCallback(() => {
    setIsMuted(prev => !prev);
  }, []);

  return {
    isMuted,
    permission,
    requestPermission,
    playAlertSound,
    notify,
    toggleMute
  };
}
