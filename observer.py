"""Read-only, offline HTML snapshot of the GENESIS research state."""
import argparse
import html
import json
from pathlib import Path
import tempfile

import genesis
import life


def esc(value):
    return html.escape(str(value), quote=True)


def render(state):
    s = life.summary(state)
    cards = "".join(
        '<article><small>'+esc(label)+'</small><strong>'+esc(value)+'</strong></article>'
        for label, value in (
            ("Циклы", s["age"]), ("Эпизоды", s["autobiographical_episodes"]),
            ("Прогнозы", s["predicted_episodes"]), ("Модели", len(s["models"])),
            ("Испытания", s["finished_challenges"]), ("Принято замен", s["accepted_challenges"])))
    rows = []
    for model in s["models"]:
        n = model["future_pairs"]
        err = model["mean_error"]
        baseline = model["baseline_error"]
        rows.append("<tr><td>"+esc(model["relation"])+"</td><td><code>"+
                    esc(json.dumps(model["program"]))+"</code></td><td>"+str(n)+
                    "</td><td>"+(f"{err:.4f}" if err is not None else "—")+
                    "</td><td>"+(f"{baseline:.4f}" if baseline is not None else "—")+"</td></tr>")
    episodes = []
    for ep in reversed(state["self_model"]["episodes"][-30:]):
        episodes.append("<details><summary>Цикл "+esc(ep["event"])+" · "+esc(ep["action"]["experiment"])+
                        " · "+str(len(ep["predictions"]))+" прогнозов</summary><pre>"+
                        esc(json.dumps(ep, ensure_ascii=False, indent=2))+"</pre></details>")
    concepts = []
    for concept in s["abstraction"]["concepts"]:
        concepts.append("<details><summary>"+esc(" + ".join(concept["members"]))+
                        " · "+str(concept["checks"])+" проверок</summary><pre>"+
                        esc(json.dumps(concept, ensure_ascii=False, indent=2))+"</pre></details>")
    composite = []
    for ep in reversed(state["abstraction"]["episodes"][-15:]):
        composite.append("<details><summary>Составной опыт "+str(ep["id"])+
                         "</summary><pre>"+esc(json.dumps(ep, ensure_ascii=False, indent=2))+"</pre></details>")
    imagined = []
    for ep in reversed(state["imagination"]["episodes"][-15:]):
        imagined.append("<details><summary>План "+str(ep["id"])+" · "+
                        esc(ep["plan"]["selected"])+"</summary><pre>"+
                        esc(json.dumps(ep, ensure_ascii=False, indent=2))+"</pre></details>")
    goals = []
    m = s["motivation"]
    if m["active_goal"]:
        goals.append("<details open><summary>Активная цель "+esc(m["active_goal"]["id"])+
                     "</summary><pre>"+esc(json.dumps(m["active_goal"], ensure_ascii=False, indent=2))+"</pre></details>")
    for g in reversed(m["recent_goals"]):
        goals.append("<details><summary>Цель "+esc(g["id"])+" · "+esc(g["reason"])+
                     " · "+esc(g["kind"])+"</summary><pre>"+
                     esc(json.dumps(g, ensure_ascii=False, indent=2))+"</pre></details>")
    dialogue = []
    packet = s["teacher"]["packet"]
    for q in packet["questions"]:
        dialogue.append("<details><summary>Вопрос "+esc(q["id"])+" · "+esc(q["effect"])+
                        "</summary><pre>"+esc(json.dumps(q, ensure_ascii=False, indent=2))+"</pre></details>")
    for claim in packet["claims"]:
        dialogue.append("<details><summary>Гипотеза · "+esc(claim["status"])+
                        " · "+esc(claim["message"]["effect"])+"</summary><pre>"+
                        esc(json.dumps(claim, ensure_ascii=False, indent=2))+"</pre></details>")
    body = s["digital_body"]
    devices = []
    if body["local"]:
        devices.append("<details open><summary>Локальное измерение</summary><pre>"+
                       esc(json.dumps(body["local"], ensure_ascii=False, indent=2))+"</pre></details>")
    for device in body["reported_devices"]:
        devices.append("<details><summary>Импортированный снимок · "+esc(device["snapshot"]["node_id"])+
                       "</summary><pre>"+esc(json.dumps(device, ensure_ascii=False, indent=2))+"</pre></details>")
    for scenario in body["hypothetical_changes"]:
        devices.append("<details><summary>Гипотетическое изменение · "+esc(scenario["type"])+
                       "</summary><pre>"+esc(json.dumps(scenario, ensure_ascii=False, indent=2))+"</pre></details>")
    lifecycle = s["life"]
    sessions = []
    for reflection in reversed(lifecycle["recent_reflections"]):
        sessions.append("<details><summary>Систематизация · цикл "+esc(reflection["at_cycle"])+
                        "</summary><pre>"+esc(json.dumps(reflection, ensure_ascii=False, indent=2))+"</pre></details>")
    knowledge = s["cognition"]
    links = []
    for edge in knowledge["graph"]["edges"]:
        links.append("<details><summary>"+esc(edge["factor"]+" → "+edge["outcome"]+
                     " · "+edge["relation"]+" · "+edge["status"])+
                     "</summary><pre>"+esc(json.dumps(edge, ensure_ascii=False, indent=2))+"</pre></details>")
    return """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>GENESIS · Наблюдатель</title><style>
*{box-sizing:border-box}body{margin:0;background:#101817;color:#e3ebe7;font:15px system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:24px}header{border-bottom:1px solid #344640;padding-bottom:18px}
h1{font-size:28px;letter-spacing:4px;margin:0;color:#a0e9b9}h2{font-size:18px;margin-top:30px}
p,small{color:#a1b7ad}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:10px}
article,details,.panel{background:#1b2825;border:1px solid #344640;border-radius:12px;padding:14px}
article strong{display:block;font-size:26px;margin-top:5px;color:#a0e9b9}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;text-align:left}th,td{padding:10px;border-bottom:1px solid #344640}
th{color:#a1b7ad;font-size:12px}code,pre{font:12px ui-monospace,monospace;overflow-wrap:anywhere;white-space:pre-wrap}
details{margin:8px 0}summary{cursor:pointer}footer{margin-top:24px;color:#a1b7ad;font-size:12px}
</style></head><body><main><header><h1>GENESIS</h1><p>Лаборатория · снимок состояния 5.1</p><code>"""+esc(s["identity"])+"""</code></header>
<h2>Индивидуальный опыт</h2><section>"""+cards+"""</section>
<p>История эпизодов начинается с цикла """+esc(s["history_from_cycle"])+"""; более ранние наблюдения сохраняются без реконструкции эпизодов.</p>
<h2>Вычислительная среда</h2><div class="panel"><pre>"""+esc(json.dumps(s["body"],ensure_ascii=False,indent=2))+"""</pre></div>
<h2>Проверяемые модели</h2><div class="panel scroll"><table><thead><tr><th>Отношение</th><th>GENE</th><th>Новые пары</th><th>Ошибка</th><th>Базовая ошибка</th></tr></thead><tbody>"""+("".join(rows) or '<tr><td colspan="5">Нет обученных моделей</td></tr>')+"""</tbody></table></div>
<h2>Последние эпизоды</h2>"""+("".join(episodes) or "<p>Нет эпизодов.</p>")+"""
<h2>Составные понятия</h2>"""+("".join(concepts) or "<p>Нет составных понятий.</p>")+"""
<h2>Перенос знаний</h2>"""+("".join(composite) or "<p>Нет составных экспериментов.</p>")+"""
<h2>Воображение и выбор действий</h2><div class="panel"><pre>"""+esc(json.dumps(s["imagination"], ensure_ascii=False, indent=2))+"""</pre></div>"""+("".join(imagined) or "<p>Нет гипотетических сценариев.</p>")+"""
<h2>Внутренние цели</h2><p>Завершено исследовательских целей: """+esc(m["completed_goals"])+"""</p>"""+("".join(goals) or "<p>Нет исследовательских целей.</p>")+"""
<h2>Учитель и диалог</h2>"""+("".join(dialogue) or "<p>Нет сообщений учителю.</p>")+"""
<h2>Словарь понятий</h2><div class="panel"><pre>"""+esc(json.dumps(packet["vocabulary"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Цифровое тело</h2><p>Импортированные снимки не являются доступными вычислительными ресурсами.</p><div class="panel"><pre>"""+esc(json.dumps(body["inventory"], ensure_ascii=False, indent=2))+"""</pre></div>"""+("".join(devices) or "<p>Нет измерений цифрового тела.</p>")+"""
<h2>История оборудования</h2><div class="panel"><pre>"""+esc(json.dumps(body["recent_history"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Жизненный цикл</h2><p>Состояние на момент последнего обновления отчёта, а не проверка активности процесса.</p><div class="panel"><pre>"""+esc(json.dumps(lifecycle["latest_session"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Систематизация памяти</h2>"""+("".join(sessions) or "<p>Нет записей систематизации.</p>")+"""
<h2>Структурная память</h2><p>Контролируемых экспериментов: """+esc(knowledge["trials"])+""" · подтверждённых связей: """+esc(knowledge["supported"])+"""</p>"""+("".join(links) or "<p>Нет проверяемых связей.</p>")+"""
<h2>Последние причинные пробы</h2><div class="panel"><pre>"""+esc(json.dumps(knowledge["recent_trials"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>GENE 2 · Многомерные модели</h2><div class="panel"><pre>"""+esc(json.dumps(s["gene2"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Изобретательность и оценка собственных возможностей</h2><p>Абстрактные задачи изолированы от реальных наблюдений. Метрика Brier измеряет точность вероятностного прогноза успеха: меньше — лучше.</p><div class="panel"><pre>"""+esc(json.dumps(s["invention"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Ассоциативная память</h2><p>Похожие воспоминания и перенос навыков на новые задачи. Сравнение числа решений, операций и раскрытий узлов не является измерением ускорения CPU.</p><div class="panel"><pre>"""+esc(json.dumps(s["association"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Рабочая память и внимание</h2><p>Фокус исследования, конкурирующие сигналы и ссылки на предыдущий опыт.</p><div class="panel"><pre>"""+esc(json.dumps(s["attention"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Рефлексия и выбор стратегии</h2><p>Предварительный выбор способа решения, его основания и сравнение с альтернативами. Стоимость — условная метрика, а не время CPU.</p><div class="panel"><pre>"""+esc(json.dumps(s["reflection"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Индивидуальный профиль</h2><p>Особенности решения задач по накопленному опыту, не психология или эмоции.</p><div class="panel"><pre>"""+esc(json.dumps(s["individuality"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Обмен гипотезами</h2><p>Утверждения других экземпляров проверяются независимо. Идентификаторы отправителей не аутентифицированы.</p><div class="panel"><pre>"""+esc(json.dumps(s["peers"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Восприятие цифровой среды</h2><p>Локальные показания, изменения и независимая проверка временных прогнозов. Недоступные датчики обозначены null.</p><div class="panel"><pre>"""+esc(json.dumps(s["perception"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Функциональная модель «Я»</h2><p>Источники собственного опыта, границы знаний и проверки непрерывности сохранённого состояния. Не доказательство сознания.</p><div class="panel"><pre>"""+esc(json.dumps(s["self_identity"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Понятия и перенос между средами</h2><p>Абстрактные отношения, калибровка и результаты на отложенных состояниях. Это моделируемая среда, а не наблюдение физического мира.</p><div class="panel"><pre>"""+esc(json.dumps(s["concepts2"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Формирование составных понятий</h2><p>Логические выражения, выбранные по учебным примерам, и проверка на других моделируемых средах.</p><div class="panel"><pre>"""+esc(json.dumps(s["induced_concepts"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Границы знаний и пересмотр моделей</h2><p>Проверка новых математических гипотез, контрпримеры и явные неизвестные. Все задачи этого раздела — симуляции.</p><div class="panel"><pre>"""+esc(json.dumps(s["model_revision"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Любопытство: активное исследование</h2><p>Выбор информативных наблюдений в сохраняемой математической среде. Сравнение со случайным выбором при равном числе проб.</p><div class="panel"><pre>"""+esc(json.dumps(s["curiosity"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Виртуальный мир объектов</h2><p>Видимые признаки, выбранные взаимодействия и проверка прогнозов на новых объектах. Все действия моделируются.</p><div class="panel"><pre>"""+esc(json.dumps(s["object_world"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Динамический мир и планирование</h2><p>Положения объектов, их свойства, прогнозы переходов и последовательности действий. Только математическая симуляция.</p><div class="panel"><pre>"""+esc(json.dumps(s["dynamic_world"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Общество: два агента</h2><p>Общий моделируемый мир, раздельный опыт, обмен наблюдениями и сравнение с парой без общения.</p><div class="panel"><pre>"""+esc(json.dumps(s["society"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Язык: изучение символов партнёра</h2><p>Раздельные словари, примеры заземления значений и проверка новых комбинаций. Грамматика задана экспериментом.</p><div class="panel"><pre>"""+esc(json.dumps(s["language"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Единое когнитивное ядро</h2><p>Модель мира, символические сообщения, прогнозы собственных действий и сравнение решений с исключённым опытом партнёра. Только симуляция.</p><div class="panel"><pre>"""+esc(json.dumps(s["unity"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Развитие навыков и выбор стратегии</h2><p>Составные фрагменты ранее построенных планов, выбор поискового метода по прошлым сравнениям и его влияние на действия.</p><div class="panel"><pre>"""+esc(json.dumps({"completed":s["unity"]["development_totals"],"active":s["unity"]["development_active"]}, ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Долговременная память между мирами</h2><p>Архив навыков с происхождением, текущий перенос и сравнение с обучением с нуля.</p><div class="panel"><pre>"""+esc(json.dumps({"archive":s["unity"]["skill_archive"],"comparison":s["unity"]["transfer_totals"],"active":s["unity"]["transfer_active"]}, ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Самостоятельные исследовательские цели</h2><p>Вопросы о неизвестных переходах, выбранные исследования и изменение объёма знаний; сравнение с фиксированным расписанием.</p><div class="panel"><pre>"""+esc(json.dumps({"completed":s["unity"]["goal_totals"],"active":s["unity"]["goal_active"]}, ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Обобщение и компактные представления</h2><p>Выбранные признаки и категории для предсказания изменений свойств объектов. Гипотезы могут ошибаться; показатели сравниваются с исходной моделью мира.</p><div class="panel"><pre>"""+esc(json.dumps({"active":s["unity"]["abstraction_active"],"completed":s["unity"]["totals"].get("goal_abstract",{})}, ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Метапознание: выбор модели</h2><p>Оценки предыдущих прогнозов, расхождения между представлениями и изменение предпочтений.</p><div class="panel"><pre>"""+esc(json.dumps({"active":s["unity"]["meta_active"],"completed":s["unity"]["meta_totals"]}, ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Индивидуальность: история познания</h2><p>Различные учебные среды, одинаковые текущие знания, различия в прогнозах и решениях. Отдельный контроль переносит историю оценок между агентами.</p><div class="panel"><pre>"""+esc(json.dumps(s["experience_profiles"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Познание других: модель партнёра</h2><p>Гипотезы о доступных партнёру сведениях и его познавательных предпочтениях, диагностические вопросы, прогнозы решений и проверка устаревших убеждений.</p><div class="panel"><pre>"""+esc(json.dumps(s["partner_model"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Сложные понятия: иерархия знаний</h2><p>Выученные определения, ссылки на предыдущие понятия, проверка более длинных траекторий и составных целей.</p><div class="panel"><pre>"""+esc(json.dumps(s["concept_hierarchy"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Функциональная модель себя</h2><p>Обучение соответствиям собственных команд и эффектов, определение возможного источника изменений, оценка достижимости целей и проверка планов.</p><div class="panel"><pre>"""+esc(json.dumps(s["functional_self"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Экзамен: изменяющийся мир</h2><p>Проверка прогнозов на отложенных переходах до и после скрытой смены правил, пересмотр памяти и планирование с изученной моделью собственных команд.</p><div class="panel"><pre>"""+esc(json.dumps(s["exam"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Становление: непрерывный мир</h2><p>Два агента, непрерывное состояние среды, связанные эпизоды собственного и полученного опыта, познавательные вопросы и пересмотр знаний. Ассоциативный прогноз и обнаруженные без разметки категории проверяются по фактическому результату. Для категорий отображаются условия, эффект и идентификаторы эпизодов; Обмен понятиями: отдельный словарь партнёра, проверка своими наблюдениями и уточнение непонятных обозначений; социальное обучение: вопросы о неопределённости партнёра, демонстрации и измерение прироста знания; воображаемые альтернативы: четыре хода, эмпирическая модель действий партнёра и проверка ближайшего прогноза; индивидуальные познавательные приоритеты: оценки полезности видов деятельности и история обратной связи; функциональный профиль себя и партнёра: прогнозы поведения, история собственных и чужих действий, влияние на воображаемые сценарии; сравнение по трём эпохам.</p><div class="panel"><pre>"""+esc(json.dumps(s["formation"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Эмерджентность: перенос на составные команды</h2><p>Новые условные команды, композиция ранее изученных переходов, проверка отложенных прогнозов и планов при сохранении или изменении правил.</p><div class="panel"><pre>"""+esc(json.dumps(s["emergence"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Экзамен второго поколения: выбор стратегии</h2><p>Сравнение переноса, прямого обучения и согласования прогнозов на проверочных примерах до выбора стратегии; независимая оценка после выбора.</p><div class="panel"><pre>"""+esc(json.dumps(s["generation_exam"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Разум: единое когнитивное ядро</h2><p>Общий интерфейс наблюдения, вывода правил, прогнозирования и планирования в разных конечных средах. Отдельная проверка отложенных наблюдений.</p><div class="panel"><pre>"""+esc(json.dumps(s["reason_core"], ensure_ascii=False, indent=2))+"""</pre></div>
<h2>Альтернативные представления</h2><p>Проверка моделей скрытых состояний и логических зависимостей, активный выбор экспериментов, сравнение с ядром 5.0.</p><div class="panel"><pre>"""+esc(json.dumps(s["representation"], ensure_ascii=False, indent=2))+"""</pre></div>
<footer>Локальный статический отчёт. Метрики показывают вычислительное поведение, а не наличие сознания.</footer></main></body></html>"""


def self_test():
    state = genesis.fresh()
    state["identity"] = "<script>alert(1)</script>"
    page = render(state)
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "Нет обученных моделей" in page
    assert "Нет составных понятий." in page
    assert "Нет гипотетических сценариев." in page
    assert "Нет исследовательских целей." in page
    assert "Нет сообщений учителю." in page
    assert "Нет измерений цифрового тела." in page
    assert "Нет записей систематизации." in page
    assert "Нет проверяемых связей." in page
    print("PASS: observer rendering and HTML escaping")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--output", type=Path, default=Path("genesis-report.html"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.state.is_file():
        parser.error("State file not found; run selfmodel.py first")
    if args.output.resolve() == args.state.resolve():
        parser.error("Output must not overwrite state")
    args.output.write_text(render(genesis.load(args.state)), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
