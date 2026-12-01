import M5, time, math, gc, os
from bayes_opt import BayesianOptimizer
from machine import I2C, Pin
from unit import Roller485Unit

MAX_TRIALS = 30
CHECK_COUNT = 5
FAIL_COST = 10.0
# Six distinct grid points, including a previously used central gain.
INITIAL = [(0,0), (0,1), (1,0), (1,1), (0.5,0.5), (0.5,0.25)]
PERIOD_US = 10000
TRIAL_MS = 3000
RISE_LIMIT_MS = 1000
EVAL_START_MS = 1000
TAU = 0.5
MAX_CURRENT = 200
START_MIN, START_MAX = 5.0, 8.0
BUMPER_MIN, BUMPER_MAX = 5.0, 9.0
RELEASE_ANGLE, STOP_ANGLE, SAFETY_ANGLE = 4.5, 6.0, 10.0
STILL_MS, STILL_GYRO, STILL_SPAN = 400, 2.0, 0.5
WAIT_START_MS, WAIT_BUMPER_MS = 30000, 15000
CYAN, YELLOW, GREEN, BLUE, RED, WHITE = 0x00FFFF, 0xFFFF00, 0x00FF00, 0x0000FF, 0xFF0000, 0xFFFFFF
motor1 = None
motor2 = None


def display(color):
    M5.Lcd.fillScreen(color)


def button_a():
    while True:
        M5.update()
        if M5.BtnA.wasPressed():
            break
        time.sleep_ms(20)
    while True:
        M5.update()
        if not M5.BtnA.isPressed():
            break
        time.sleep_ms(10)
    time.sleep_ms(100)
    M5.update()


def stop_motors():
    for m in (motor1, motor2):
        if m is not None:
            try:
                m.set_motor_max_current(0)
            except Exception as e:
                print('Current stop:',repr(e))
    for m in (motor1, motor2):
        if m is not None:
            try:
                m.set_motor_output_state(0)
            except Exception as e:
                print('Output stop:',repr(e))


def initialize_motors():
    global motor1,motor2
    i2c = I2C(0,scl=Pin(33),sda=Pin(32),freq=100000)
    devices = i2c.scan()
    print('I2C:',devices)
    if 0x64 not in devices or 0x65 not in devices:
        raise RuntimeError('Motor not found')
    motor1 = Roller485Unit(i2c,address=0x64,mode=Roller485Unit.I2C_MODE)
    motor2 = Roller485Unit(i2c,address=0x65,mode=Roller485Unit.I2C_MODE)
    for m in (motor1,motor2):
        m.set_motor_output_state(0)
        m.set_motor_mode(3)
        m.set_motor_max_current(0)


def calibrate():
    display(YELLOW)
    total_angle = 0.0
    total_gyro = 0.0
    for i in range(200):
        ax,ay,az = M5.Imu.getAccel()
        gx,gy,gz = M5.Imu.getGyro()
        total_angle += math.degrees(math.atan2(ay,az))
        total_gyro += gx
        time.sleep_ms(10)
    offsets = total_angle/200.0,total_gyro/200.0
    print('Offsets:',offsets)
    return offsets


def measure_still(angle_offset,gyro_bias):
    angles=[]
    max_gyro=0.0
    start=time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(),start) < STILL_MS:
        M5.update()
        if M5.BtnA.wasPressed():
            raise RuntimeError('Button A stop')
        ax,ay,az=M5.Imu.getAccel()
        gx,gy,gz=M5.Imu.getGyro()
        angles.append(math.degrees(math.atan2(ay,az))-angle_offset)
        max_gyro=max(max_gyro,abs(gx-gyro_bias))
        time.sleep_ms(10)
    theta=sum(angles)/len(angles)
    still=max_gyro <= STILL_GYRO and max(angles)-min(angles) <= STILL_SPAN
    return theta,still


def wait_angle(angle_offset,gyro_bias,minimum,maximum,timeout_ms,label):
    start=time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(),start) < timeout_ms:
        theta,still=measure_still(angle_offset,gyro_bias)
        if still and minimum <= abs(theta) <= maximum:
            print(label,round(theta,3))
            return theta
    raise RuntimeError(label+' timeout')


def trial_run(angle_offset,gyro_bias,initial_theta,kp,kd,trial):
    ax,ay,az=M5.Imu.getAccel()
    angle=math.degrees(math.atan2(ay,az))
    reason='Time limit'
    released=False
    rise_ms=-1
    min_theta=max_theta=final_theta=initial_theta
    min_abs_theta=abs(initial_theta)
    cycles=eval_samples=upright_samples=0
    sum_sq=0.0
    max_command=max_dt=0
    gc.collect()
    gc.disable()
    start_us=time.ticks_us()
    try:
        motor1.set_motor_max_current(0)
        motor2.set_motor_max_current(0)
        motor1.set_motor_output_state(1)
        motor2.set_motor_output_state(1)
        display(GREEN)
        start_us=time.ticks_us()
        last_us=start_us
        next_us=time.ticks_add(start_us,PERIOD_US)
        while True:
            while time.ticks_diff(next_us,time.ticks_us()) > 0:
                pass
            now=time.ticks_us()
            dt_us=time.ticks_diff(now,last_us)
            last_us=now
            max_dt=max(max_dt,dt_us)
            if dt_us <= 0 or dt_us > 20000:
                reason='Cycle timeout'
                break
            M5.update()
            if M5.BtnA.wasPressed():
                reason='Button A stop'
                break
            ax,ay,az=M5.Imu.getAccel()
            gx,gy,gz=M5.Imu.getGyro()
            gx -= gyro_bias
            dt=dt_us/1000000.0
            accel_angle=math.degrees(math.atan2(ay,az))
            alpha=TAU/(TAU+dt)
            angle=alpha*(angle+gx*dt)+(1-alpha)*accel_angle
            theta=angle-angle_offset
            final_theta=theta
            min_theta=min(min_theta,theta)
            max_theta=max(max_theta,theta)
            min_abs_theta=min(min_abs_theta,abs(theta))
            cycles += 1
            elapsed_us=time.ticks_diff(now,start_us)
            elapsed_ms=elapsed_us/1000.0
            if abs(theta) >= SAFETY_ANGLE:
                reason='Angle safety limit'
                break
            if not released and abs(theta) <= RELEASE_ANGLE:
                released=True
                rise_ms=round(elapsed_ms)
            if released and abs(theta) >= STOP_ANGLE:
                reason='Fall'
                break
            if not released and elapsed_ms >= RISE_LIMIT_MS:
                reason='Rise failure'
                break
            if elapsed_us >= EVAL_START_MS*1000 and elapsed_us <= TRIAL_MS*1000:
                sum_sq += theta*theta
                eval_samples += 1
                if abs(theta) < 2.0:
                    upright_samples += 1
            u=-kp*theta-kd*gx
            u=max(-MAX_CURRENT,min(MAX_CURRENT,u))
            current=int(u)
            max_command=max(max_command,abs(current))
            motor1.set_motor_max_current(current)
            motor2.set_motor_max_current(-current)
            if elapsed_us >= TRIAL_MS*1000:
                reason='Time limit'
                break
            next_us=time.ticks_add(next_us,PERIOD_US)
    finally:
        stop_motors()
        gc.enable()
    elapsed_ms=round(time.ticks_diff(time.ticks_us(),start_us)/1000.0)
    valid=(reason=='Time limit' and released and eval_samples>=190)
    rms=math.sqrt(sum_sq/eval_samples) if valid else -1.0
    return {'trial':trial,'kp':kp,'kd':kd,'reason':reason,
            'elapsed_ms':elapsed_ms,'samples':cycles,'initial_theta':initial_theta,
            'final_theta':final_theta,'min_theta':min_theta,'max_theta':max_theta,
            'min_abs_theta':min_abs_theta,'rms':rms,'eval_samples':eval_samples,
            'upright_ms':upright_samples*PERIOD_US/1000.0,'rise_ms':rise_ms,
            'max_command':max_command,'max_dt_ms':max_dt/1000.0,'released':released}


# Prediction using the same standardized GP as suggest().
def predicted_best(bo):
    n = len(bo.X)
    K = [[bo.kernel(a,b) for b in bo.X] for a in bo.X]
    for i in range(n):
        K[i][i] += bo.noise
    L = bo.cholesky(K)
    mean = sum(bo.Y)/n
    sd = max(1e-8, math.sqrt(sum((v-mean)**2 for v in bo.Y)/n))
    alpha = bo.backward(L, bo.forward(L, [(v-mean)/sd for v in bo.Y]))
    best = None
    best_mu = float('inf')
    m = bo.grid_size-1
    for i in range(m+1):
        for j in range(m+1):
            point = (i/m,j/m)
            mu = sum(bo.kernel(point,bo.X[t])*alpha[t] for t in range(n))
            if mu < best_mu:
                best, best_mu = point, mu
    return best, mean+sd*best_mu

FIELDS = ('phase','trial','x','y','kp','kd','reason','rms','cost',
          'elapsed_ms','samples','initial_theta','final_theta','min_theta',
          'max_theta','min_abs_theta','eval_samples','upright_ms','rise_ms',
          'max_command','max_dt_ms','released','calc_ms')


def new_path():
    names = os.listdir('/flash')
    i = 1
    while ('bo_pendulum_%03d.csv' % i in names or
           'bo_pendulum_%03d_summary.csv' % i in names):
        i += 1
    return '/flash/bo_pendulum_%03d.csv' % i


def execute(f, offsets, point, n, phase, calc_ms):
    kp,kd = 80*point[0],4*point[1]
    print(phase,n,'Kp',kp,'Kd',kd)
    display(BLUE)
    initial = wait_angle(offsets[0], offsets[1], START_MIN, START_MAX, WAIT_START_MS, 'Start')
    result = trial_run(offsets[0],offsets[1],initial,kp,kd,n)
    reason = result['reason']
    fatal = reason not in ('Time limit','Fall','Rise failure') or (reason == 'Time limit' and result['rms'] < 0)
    cost = '' if fatal else (result['rms'] if result['rms'] >= 0 else FAIL_COST)
    result.update({'phase':phase,'x':point[0],'y':point[1],'cost':cost,'calc_ms':calc_ms})
    f.write(','.join(str(result[k]) for k in FIELDS)+'\n')
    f.flush()
    print('Saved:',result)
    if fatal:
        raise RuntimeError('Safety or invalid trial: '+reason)
    display(YELLOW)
    wait_angle(offsets[0], offsets[1], BUMPER_MIN, BUMPER_MAX, WAIT_BUMPER_MS, 'Bumper')
    time.sleep_ms(300)
    return cost


# Save a separate summary without changing the trial CSV format.
def save_summary(path, candidates, scores, means, selected):
    summary = path[:-4] + '_summary.csv'
    with open(summary, 'w') as f:
        f.write('candidate,kp,kd,mean_cost,mean_rms,successes,trials,selected\n')
        for i, (phase, point) in enumerate(candidates):
            count = sum(c < FAIL_COST for c in scores[i])
            rms = means[i] if count == len(scores[i]) else ''
            row = (phase, 80*point[0], 4*point[1], means[i], rms,
                   count, len(scores[i]), int(i == selected))
            f.write(','.join(str(v) for v in row) + '\n')
    return summary


def show_summary(path, candidates, scores, means, selected, saved):
    # Core2 LCD: 320 x 240. Use ASCII for the built-in font.
    lcd = M5.Lcd
    lcd.fillScreen(0x000000)
    lcd.setTextSize(2)
    lcd.setTextColor(GREEN if selected is not None else YELLOW)
    lcd.setCursor(8, 8)
    lcd.print('Optimization complete')
    lcd.setTextColor(WHITE)
    if selected is not None:
        phase, point = candidates[selected]
        source = 'Measured best' if phase == 'check_measured' else 'Predicted best'
        if len(candidates) == 1:
            source = 'Measured = predicted'
        lines = ['Kp: %.1f' % (80*point[0]), 'Kd: %.2f' % (4*point[1]),
                 'Mean RMS: %.3f deg' % means[selected],
                 'Success: %d/%d' % (sum(c < FAIL_COST for c in scores[selected]), len(scores[selected])),
                 source]
    else:
        lines = ['No recommended gain', 'No candidate passed', 'all validation trials']
    for j, line in enumerate(lines):
        lcd.setCursor(8, 40 + j*27)
        lcd.print(line)
    lcd.setTextSize(1)
    lcd.setCursor(8, 190)
    lcd.print(path.split('/')[-1])
    lcd.setCursor(8, 207)
    lcd.print('Summary saved' if saved else 'Summary save FAILED')


def run():
    M5.begin()
    display(CYAN)
    initialize_motors()
    print('Upright; press A to calibrate')
    button_a()
    offsets = calibrate()
    print('Place against bumper; press A to start')
    button_a()
    bo = BayesianOptimizer(length_scale=0.25,noise=0.01,kappa=2.0,grid_size=21)
    path = new_path()
    print('CSV:',path)
    with open(path,'w') as f:
        f.write(','.join(FIELDS)+'\n')
        f.flush()
        for n in range(1,MAX_TRIALS+1):
            display(CYAN)
            gc.collect()
            start = time.ticks_ms()
            point = INITIAL[n-1] if n <= len(INITIAL) else bo.suggest()
            calc = time.ticks_diff(time.ticks_ms(),start)
            # A during computation is checked before any motor activation.
            M5.update()
            if M5.BtnA.wasPressed() or M5.BtnA.isPressed():
                raise RuntimeError('Button A stop')
            cost = execute(f,offsets,point,n,'initial' if n<=len(INITIAL) else 'bayes',calc)
            bo.add(point[0],point[1],cost)
        bx,by,bv = bo.best()
        if bv >= FAIL_COST:
            raise RuntimeError('No successful trial')
        measured = (bx,by)
        display(CYAN)
        start = time.ticks_ms()
        predicted,mu = predicted_best(bo)
        calc = time.ticks_diff(time.ticks_ms(),start)
        print('Measured:',measured,bv,'Predicted:',predicted,mu)
        M5.update()
        if M5.BtnA.wasPressed() or M5.BtnA.isPressed():
            raise RuntimeError('Button A stop')
        candidates = [('check_measured',measured)]
        if predicted != measured:
            candidates.append(('check_predicted',predicted))
        # Explicit confirmation before the additional validation trials.
        print('Press A to start validation')
        display(BLUE)
        button_a()
        scores = [[] for _ in candidates]
        n = MAX_TRIALS
        for r in range(CHECK_COUNT):
            for i,(phase,point) in enumerate(candidates):
                n += 1
                scores[i].append(execute(f,offsets,point,n,phase,calc if r==0 and phase=='check_predicted' else 0))
        means = [sum(v)/len(v) for v in scores]
        for i,(phase,point) in enumerate(candidates):
            print(phase,'Kp',80*point[0],'Kd',4*point[1],'mean cost',means[i], 'successes',sum(v<FAIL_COST for v in scores[i]))
        eligible = [i for i,v in enumerate(scores) if all(c<FAIL_COST for c in v)]
        selected = None
        if eligible:
            i = min(eligible,key=lambda j:means[j])
            selected = i
            point = candidates[i][1]
            print('Recommended Kp',80*point[0],'Kd',4*point[1],'mean RMS',means[i])
        else:
            print('No candidate passed all validation trials')
    stop_motors()
    saved = False
    try:
        summary = save_summary(path,candidates,scores,means,selected)
        saved = True
        print('Summary:',summary)
    except Exception as e:
        print('Summary save failed:',repr(e))
    show_summary(path,candidates,scores,means,selected,saved)
    print('Complete:',path)


try:
    run()
except Exception as e:
    print('Stopped:',repr(e))
    try:
        display(RED)
    except Exception:
        pass
finally:
    stop_motors()
    gc.enable()
while True:
    time.sleep_ms(200)
