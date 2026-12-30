import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const scenarios = [
  { type: 'Phone detected', severity: 'high', description: 'A phone was visible for 2 seconds.' },
  { type: 'Second person', severity: 'high', description: 'A second person was visible for 2 seconds.' },
  { type: 'No face detected', severity: 'medium', description: 'No face was visible for 5 seconds.' },
  { type: 'Looking away', severity: 'low', description: 'Head or gaze direction changed for 4 seconds.' },
  { type: 'Repeated looking down', severity: 'medium', description: 'Three downward looks occurred within 1 minute.' },
];

async function api(path, options) {
  const response = await fetch('/api' + path, options);
  if (!response.ok) throw new Error('Server returned ' + response.status);
  return response.json();
}

function App() {
  const [view, setView] = useState(location.hash === '#examiner' ? 'examiner' : 'examinee');
  const [events, setEvents] = useState([]);
  const [connected, setConnected] = useState(false);
  const [reviewError, setReviewError] = useState('');

  async function refreshEvents() {
    try {
      setEvents(await api('/events'));
      setConnected(true);
    } catch {
      setConnected(false);
    }
  }

  useEffect(() => {
    function navigate() { setView(location.hash === '#examiner' ? 'examiner' : 'examinee'); }
    window.addEventListener('hashchange', navigate);
    refreshEvents();
    const timer = setInterval(refreshEvents, 1500);
    return () => {
      window.removeEventListener('hashchange', navigate);
      clearInterval(timer);
    };
  }, []);

  async function simulate(event) {
    await api('/events/simulate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(event),
    });
    await refreshEvents();
  }

  async function reviewEvent(id, status) {
    try {
      await api('/events/' + id + '/review', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ status }),
      });
      setReviewError('');
      await refreshEvents();
    } catch {
      setReviewError('Could not save the review. Please retry.');
    }
  }

  return (
    <>
      <header className="header">
        <div className="brand"><span className="brand-icon">◎</span> Exam Monitor</div>
        <nav aria-label="Main navigation">
          <a href="#examinee" className={view === 'examinee' ? 'selected' : ''}>Examinee</a>
          <a href="#examiner" className={view === 'examiner' ? 'selected' : ''}>Examiner</a>
        </nav>
        <span className={'demo-status' + (connected ? ' online' : '')}><span /> {connected ? 'Server online' : 'Server offline'}</span>
      </header>
      <main>
        {view === 'examinee'
          ? <Examinee events={events} onEvent={simulate} />
          : <Examiner events={events} onReview={reviewEvent} error={reviewError} />}
      </main>
      <footer>Exam Monitor · Classroom demonstration · Events require human review.</footer>
    </>
  );
}

function drawOverlay(canvas, result) {
  if (!canvas || !result) return;
  canvas.width = result.width;
  canvas.height = result.height;
  const context = canvas.getContext('2d');
  context.lineWidth = 2;
  context.font = '13px sans-serif';
  function box(bounds, label, color) {
    const [x1, y1, x2, y2] = bounds;
    context.strokeStyle = context.fillStyle = color;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.fillText(label, x1 + 3, Math.max(14, y1 - 5));
  }
  for (const object of result.objects) box(object.bbox, object.class_name + ' ' + Math.round(object.confidence * 100) + '%', '#55e2b5');
  for (const face of result.faces) box(face.bbox, 'Face', '#66b8ff');
  context.fillStyle = '#55e2b5';
  for (const point of result.landmarks) {
    context.beginPath(); context.arc(point.x, point.y, 2, 0, Math.PI * 2); context.fill();
  }
  context.fillStyle = '#ffd36e';
  for (const hand of result.hands) {
    for (const [x, y] of hand.points) {
      context.beginPath(); context.arc(x, y, 3, 0, Math.PI * 2); context.fill();
    }
  }
  if (result.gaze) {
    const [x, y] = result.gaze.gaze_origin;
    const [dx, dy] = result.gaze.gaze_vector;
    context.strokeStyle = '#f596ec';
    context.beginPath(); context.moveTo(x, y); context.lineTo(x + dx * 150, y + dy * 150); context.stroke();
  }
}

const questions = [
  { text: 'Which data structure follows the Last In, First Out (LIFO) principle?', choices: ['Queue', 'Stack', 'Linked list', 'Binary tree'] },
  { text: 'What is the time complexity of binary search on a sorted array?', choices: ['O(1)', 'O(n)', 'O(log n)', 'O(n²)'] },
  { text: 'Which Python keyword is used to define a function?', choices: ['class', 'func', 'return', 'def'] },
  { text: 'Which of the following is an example of a relational database?', choices: ['PostgreSQL', 'Redis', 'HTML', 'Git'] },
  { text: 'What is the primary purpose of an operating system?', choices: ['Design web pages', 'Manage hardware and software resources', 'Translate all code to JavaScript', 'Store files in the cloud'] },
  { text: 'Which protocol is commonly used to securely transfer web pages?', choices: ['FTP', 'HTTP', 'HTTPS', 'SMTP'] },
  { text: 'What is the output of len([2, 4, 6]) in Python?', choices: ['2', '3', '6', '12'] },
  { text: 'Which logic gate produces an output of 1 only when both inputs are 1?', choices: ['OR', 'NOT', 'XOR', 'AND'] },
];

function loadExam() {
  try {
    const saved = sessionStorage.getItem('demo-exam');
    if (saved) return JSON.parse(saved);
  } catch {}
  return { answers: {}, marked: [], current: 0, deadline: Date.now() + 30 * 60 * 1000, submitted: false };
}

function Examinee({ events, onEvent }) {
  const [studentId, setStudentId] = useState('s1');
  const [cameraActive, setCameraActive] = useState(false);
  const [result, setResult] = useState(null);
  const [monitorError, setMonitorError] = useState('');
  const overlay = useRef(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [exam, setExam] = useState(loadExam);
  const [remaining, setRemaining] = useState(() => Math.max(0, Math.ceil((exam.deadline - Date.now()) / 1000)));
  const [review, setReview] = useState(false);
  const video = useRef(null);
  const stream = useRef(null);

  useEffect(() => () => {
    stream.current?.getTracks().forEach(track => track.stop());
  }, []);

  useEffect(() => {
    sessionStorage.setItem('demo-exam', JSON.stringify(exam));
  }, [exam]);

  useEffect(() => {
    if (exam.submitted) return;
    function tick() {
      const seconds = Math.max(0, Math.ceil((exam.deadline - Date.now()) / 1000));
      setRemaining(seconds);
      if (seconds === 0) setExam(previous => ({ ...previous, submitted: true }));
    }
    tick();
    const timer = setInterval(tick, 1000);
    return () => clearInterval(timer);
  }, [exam.deadline, exam.submitted]);

  async function startCamera() {
    setError('');
    try {
      const cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (!video.current) {
        cameraStream.getTracks().forEach(track => track.stop());
        return;
      }
      stream.current = cameraStream;
      video.current.srcObject = cameraStream;
      setCameraActive(true);
    } catch {
      setError('Camera unavailable. You can continue the demo exam.');
    }
  }

  useEffect(() => {
    if (!cameraActive || !studentId.trim()) return;
    let cancelled = false;
    let timer;
    const canvas = document.createElement('canvas');
    const controller = new AbortController();

    async function sendFrame() {
      const started = performance.now();
      try {
        if (video.current?.readyState >= 2) {
          const width = Math.min(video.current.videoWidth, 640);
          canvas.width = width;
          canvas.height = Math.round(video.current.videoHeight * width / video.current.videoWidth);
          canvas.getContext('2d').drawImage(video.current, 0, 0, canvas.width, canvas.height);
          const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.8));
          if (cancelled || !blob) return;
          const body = new FormData();
          body.append('student_id', studentId.trim());
          body.append('image', blob, 'frame.jpg');
          const prediction = await api('/frame', { method: 'POST', body, signal: controller.signal });
          if (!cancelled) {
            setResult(prediction);
            setMonitorError('');
            drawOverlay(overlay.current, prediction);
          }
        }
      } catch {
        if (!cancelled) setMonitorError('Monitoring unavailable. Retrying…');
      } finally {
        if (!cancelled) timer = setTimeout(sendFrame, Math.max(0, 200 - (performance.now() - started)));
      }
    }

    sendFrame();
    return () => {
      cancelled = true;
      clearTimeout(timer);
      controller.abort();
      setResult(null);
      setMonitorError('');
    };
  }, [cameraActive, studentId]);

  function stopCamera() {
    stream.current?.getTracks().forEach(track => track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    setCameraActive(false);
  }

  useEffect(() => {
    if (exam.submitted) stopCamera();
  }, [exam.submitted]);

  async function simulate(scenario) {
    if (!studentId.trim()) return;
    try {
      await onEvent({ type: scenario.type, studentId: studentId.trim() });
      setNotice(scenario.type + ' added to the examiner queue.');
    } catch {
      setNotice('Could not send demo event. Check the server.');
    }
  }

  function goTo(current) {
    setExam(previous => ({ ...previous, current }));
    setReview(false);
  }

  const question = questions[exam.current];
  const answered = Object.keys(exam.answers).length;
  const flagged = exam.marked.includes(exam.current);
  const timerText = [Math.floor(remaining / 60), remaining % 60].map(value => String(value).padStart(2, '0')).join(':');

  return (
    <div className="exam-page">
      <div className="exam-top">
        <div><p className="eyebrow">Practice examination</p><h1>Computer Science Fundamentals</h1>
          <p className="muted">8 multiple-choice questions · 1 mark each</p></div>
        <div className={'exam-timer' + (remaining < 300 ? ' timer-warning' : '')}>
          <span>Time remaining</span><strong>{exam.submitted ? 'Submitted' : timerText}</strong>
        </div>
      </div>
      <section className="card monitoring-panel" aria-label="Exam monitoring">
        <div className="monitor-camera">
          <div className="card-heading">
            <h2>Webcam preview</h2>
            <span className={cameraActive ? 'pill active' : 'pill'}>{cameraActive ? '● On' : '○ Off'}</span>
          </div>
          <div className="camera">
            <video ref={video} autoPlay playsInline muted />
            {cameraActive && <canvas ref={overlay} className="camera-overlay" />}
            {!cameraActive && <div className="camera-placeholder"><span className="camera-icon">◉</span><strong>Camera off</strong></div>}
          </div>
          <button className="full-button" disabled={exam.submitted} onClick={cameraActive ? stopCamera : startCamera}>{cameraActive ? 'Stop camera' : 'Start camera'}</button>
          {error && <p className="error" role="alert">{error}</p>}
        </div>
        <div className="monitor-stats">
          <div className="card-heading">
            <div><h2>Monitoring statistics</h2><p>{monitorError || (cameraActive ? (result ? "Live model observations · " + result.processing_ms + " ms/frame" : "Initializing models and waiting for a frame…") : "Start the camera to view model outputs.")}</p></div>
            <span className={"monitor-demo" + (result ? " live" : "")}>{result ? "Live" : "Standby"}</span>
          </div>
          <div className="monitor-grid">
            {[
              ['Objects detected', result?.objects.length, result?.objects.map(object => object.class_name.replaceAll('_', ' ')).join(', ') || 'None detected'],
              ['Faces detected', result?.faces.length, 'Visible faces'],
              ['Facial landmarks', result?.landmarks.length, 'Face points'],
              ['Head pose', result?.head?.head_direction?.replaceAll('_', ' '), 'Estimated direction'],
              ['Eye gaze', result?.gaze ? Math.round(result.gaze.gaze_yaw) + '° / ' + Math.round(result.gaze.gaze_pitch) + '°' : null, 'Yaw / pitch'],
              ['Hands detected', result?.hands.length, 'Tracked hands'],
              ['Hand interaction', result ? (result.features.hand_obj_interaction ? 'Detected' : 'None') : null, 'Estimated object contact'],
              ['Gaze target', result ? (['phone', 'book', 'laptop'].find(name => result.features['eye_' + name + '_interaction'] === 1) || (result.features.eye_obj_interaction === null ? 'Unavailable' : 'None')) : null, 'Estimated target'],
              ['Events logged', events.filter(event => event.studentId === studentId.trim()).length, 'Review queue'],
            ].map(([label, value, detail]) =>
              <div className="monitor-stat" key={label}><span>{label}</span><strong>{value ?? '—'}</strong><small>{value === null || value === undefined ? 'No result' : detail}</small></div>)}
          </div>
          <label className="field monitor-student">Student ID<input value={studentId} disabled={cameraActive} onChange={e => setStudentId(e.target.value)} /></label>
        </div>
      </section>
      <div className="exam-progress"><div><span>Exam progress</span><strong>{answered} of {questions.length} answered</strong></div>
        <div className="progress-track"><div style={{ width: (answered / questions.length * 100) + '%' }} /></div>
      </div>
      <div className="exam-layout">
        <div className="exam-main">
          {exam.submitted ? (
            <section className="card completion">
              <div className="completion-icon">✓</div><h2>Exam submitted</h2>
              <p>Your responses have been recorded for this demo session.</p>
              <div className="submission-summary"><div><strong>{answered}</strong><span>Answered</span></div><div><strong>{questions.length - answered}</strong><span>Unanswered</span></div></div>
              <button onClick={() => { setExam({ answers: {}, marked: [], current: 0, deadline: Date.now() + 30 * 60 * 1000, submitted: false }); setReview(false); }}>Start new practice exam</button>
            </section>
          ) : review ? (
            <section className="card question-card">
              <div className="question-meta"><span>Submission review</span></div>
              <h2>Ready to submit your exam?</h2>
              <p className="muted">You have answered {answered} of {questions.length} questions. {questions.length - answered} remain unanswered.</p>
              <div className="submission-summary"><div><strong>{answered}</strong><span>Answered</span></div><div><strong>{questions.length - answered}</strong><span>Unanswered</span></div></div>
              <div className="question-actions"><button onClick={() => setReview(false)}>Return to exam</button><button className="primary" onClick={() => setExam(previous => ({ ...previous, submitted: true }))}>Confirm submission</button></div>
            </section>
          ) : (
            <section className="card question-card">
              <div className="question-meta"><span>Question {exam.current + 1} of {questions.length}</span><span>1 mark</span></div>
              <h2>{question.text}</h2>
              <p className="muted">Select one answer.</p>
              <div className="choices" role="radiogroup" aria-label="Answer choices">
                {question.choices.map((choice, index) => (
                  <label className={'choice' + (exam.answers[exam.current] === index ? ' chosen' : '')} key={choice}>
                    <input type="radio" name="answer" checked={exam.answers[exam.current] === index} onChange={() => setExam(previous => ({ ...previous, answers: { ...previous.answers, [previous.current]: index } }))} />
                    <span className="choice-letter">{String.fromCharCode(65 + index)}</span><span>{choice}</span>
                  </label>
                ))}
              </div>
              <div className="question-tools">
                <button className={flagged ? 'marked' : ''} onClick={() => setExam(previous => ({ ...previous, marked: flagged ? previous.marked.filter(index => index !== previous.current) : [...previous.marked, previous.current] }))}>{flagged ? '⚑ Marked for review' : '⚐ Mark for review'}</button>
                <button className="text-button" disabled={exam.answers[exam.current] === undefined} onClick={() => setExam(previous => { const answers = { ...previous.answers }; delete answers[previous.current]; return { ...previous, answers }; })}>Clear answer</button>
              </div>
              <div className="question-actions">
                <button disabled={exam.current === 0} onClick={() => goTo(exam.current - 1)}>← Previous</button>
                {exam.current < questions.length - 1
                  ? <button className="primary" onClick={() => goTo(exam.current + 1)}>Next question →</button>
                  : <button className="primary" onClick={() => setReview(true)}>Review submission →</button>}
              </div>
            </section>
          )}
          <section className="card exam-instructions"><h2>Exam instructions</h2><ul><li>Select one answer per question.</li><li>Use the question navigator to revisit or mark questions for review.</li><li>Submit all responses when you have finished.</li></ul></section>
        </div>
        <aside className="sidebar exam-sidebar">
          <section className="card">
            <div className="card-heading"><h2>Question navigator</h2></div>
            <div className="question-nav">
              {questions.map((_, index) => <button key={index} disabled={exam.submitted} onClick={() => goTo(index)} aria-label={'Question ' + (index + 1)} aria-current={exam.current === index ? 'step' : undefined}
                className={(exam.answers[index] !== undefined ? 'answered ' : '') + (exam.marked.includes(index) ? 'flagged ' : '') + (exam.current === index ? 'current' : '')}>{index + 1}</button>)}
            </div>
            <div className="nav-legend"><span><i className="answered" /> Answered</span><span><i /> Unanswered</span><span><i className="flagged" /> Marked</span></div>
            <button className="primary full-button" disabled={exam.submitted} onClick={() => setReview(true)}>Submit exam</button>
          </section>
          <details className="card demo-tools">
            <summary>Demo monitoring controls</summary>
            <div className="divider" />
            <h3>Simulate an event</h3>
            <div className="scenario-list">
              {scenarios.map(scenario => <button className="scenario" key={scenario.type} disabled={!studentId.trim()} onClick={() => simulate(scenario)}>
                <span className={'dot ' + scenario.severity} />{scenario.type}<span className="arrow">+</span>
              </button>)}
            </div>
            {notice && <p className="notice" role="status">{notice}</p>}
          </details>
        </aside>
      </div>
    </div>
  );
}

function Examiner({ events, onReview, error }) {
  const [filter, setFilter] = useState('all');
  const pending = events.filter(event => event.status === 'pending').length;
  const confirmed = events.filter(event => event.status === 'confirmed').length;
  const dismissed = events.filter(event => event.status === 'dismissed').length;
  const shown = events.filter(event => filter === 'all' || event.status === filter);

  return (
    <>
      <div className="page-title"><div><p className="eyebrow">Examiner workspace</p><h1>Event review</h1>
        <p>Review monitoring events and record your decision.</p></div></div>
      <div className="stats">
        {[['Total events', events.length], ['Pending review', pending], ['Confirmed', confirmed], ['Dismissed', dismissed]].map(([label, value]) =>
          <div className="card stat" key={label}><span>{label}</span><strong>{value}</strong></div>)}
      </div>
      <section className="card events-card">
        <div className="card-heading"><div><h2>Event log</h2><p>Live and simulated events from the examinee workspace</p></div>
          <select aria-label="Filter events" value={filter} onChange={e => setFilter(e.target.value)}>
            <option value="all">All events</option><option value="pending">Pending</option><option value="confirmed">Confirmed</option><option value="dismissed">Dismissed</option>
          </select>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {!shown.length && <div className="empty"><span>◎</span><h3>No events to review</h3><p>Simulate an event from the examinee workspace.</p><a href="#examinee">Go to examinee view →</a></div>}
        {shown.map(event => <article className="event" key={event.id}>
          <div className="snapshot">{event.snapshot ? <img src={event.snapshot} alt="Event frame" /> : <><span>▧</span><small>Demo snapshot</small></>}</div>
          <div className="event-info">
            <div className="event-title"><h3>{event.type}</h3><span className={'severity ' + event.severity}>{event.severity}</span></div>
            <p>{event.description}</p>
            <small>{event.studentId} · {new Date(event.time).toLocaleString()} · {event.source === 'live' ? 'Live event' : 'Demo event'}</small>
          </div>
          <div className="event-actions">
            <span className={'review ' + event.status}>{event.status}</span>
            {event.status === 'pending' && <div>
              <button onClick={() => onReview(event.id, 'dismissed')}>Dismiss</button>
              <button className="primary" onClick={() => onReview(event.id, 'confirmed')}>Confirm</button>
            </div>}
          </div>
        </article>)}
      </section>
    </>
  );
}

createRoot(document.getElementById('root')).render(<App />);
