/*
 * This file is part of CUVISTA - Cuda Video Stabilizer
 * Copyright (c) 2023 Rainer Bitschi cuvista@a1.net
 *
 * This program is free software : you can redistribute it and /or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.If not, see < http://www.gnu.org/licenses/>.
 */

#include <QDebug>
#include <QCloseEvent>
#include <QMediaDevices>
#include <QAudioDevice>
#include <QVideoSink>
#include <algorithm>

#include "player.h"
#include "MovieFrame.hpp"
#include "MovieReader.hpp"
#include "ErrorLogger.hpp"


//-------------------------------------------------
//------------- Player Window ---------------------
//-------------------------------------------------

PlayerWindow::PlayerWindow(QWidget* parent) :
    QMainWindow(parent)
{
    ui.setupUi(this);
    setWindowModality(Qt::ApplicationModal);
    connect(ui.btnPause, &QPushButton::clicked, this, &PlayerWindow::pause);
    connect(ui.btnStop, &QPushButton::clicked, this, &PlayerWindow::close);
    connect(this, &PlayerWindow::sigUpdate, ui.videoWidget->videoSink(), &QVideoSink::videoFrameChanged);
    connect(this, &PlayerWindow::sigLate, ui.lblRealtime, &QLabel::setVisible);
    connect(ui.sliderVolume, &QSlider::valueChanged, this, &PlayerWindow::sigVolume);
}

void PlayerWindow::open(bool hasAudio) {
    ui.lblStatus->setText("Buffering...");
    ui.sliderVolume->setEnabled(hasAudio);
    QPixmap speaker = hasAudio ? mSpeakerOn : mSpeakerOff;
    ui.lblSpeaker->setPixmap(speaker.scaled(18, 18, Qt::KeepAspectRatio, Qt::SmoothTransformation));
    ui.lblRealtime->setVisible(false);
    ui.btnPause->setChecked(false);
    isPaused = false;
}

void PlayerWindow::progress(QString str, QString status) {
    ui.lblFrame->setText(str);
    ui.lblStatus->setText(status);
}

void PlayerWindow::pause() {
    bool p = ui.btnPause->isChecked();
    ui.lblStatus->setText(p ? "Pausing..." : "Playing...");
    isPaused = p;
}

void PlayerWindow::closeEvent(QCloseEvent* event) {
    cancel();
    isPaused = false;

    //hide only after output is terminated in main window
    event->ignore();
}

int PlayerWindow::getAudioVolume() {
    return ui.sliderVolume->value();
}


//-------------------------------------------------
//------------- Writer Class ----------------------
//-------------------------------------------------

PlayerWriter::PlayerWriter(MainData& data, MovieReader& reader, PlayerWindow* player, QImage imageWorking, int audioStreamIndex) :
    NullWriter(data, reader),
    mPlayer { player },
    mImageWorking { imageWorking },
    mAudioStreamIndex { audioStreamIndex },
    mPlayAudio { false },
    mAudioSink { nullptr },
    mAudioIODevice { nullptr } {}

//---- on gui thread
void PlayerWriter::open(OutputOption outputOption) {
    //set up placeholder frame
    QImage image = imageScaledToFit(mImageWorking, mData.wOut, mData.h).convertToFormat(QImage::Format_RGBA8888);
    mVideoFrame = QVideoFrame(image);

    //set up video frame
    mVideoFormat = QVideoFrameFormat(QSize(mData.wOut, mData.h), QVideoFrameFormat::Format_RGBX8888);
    mVideoImage = ImageRgba(mData.h, mData.w, mData.stride4);
    mStretcher = ImageStretcher(mData.w, mData.wOut, mData.wOut * 4);

    //handling input streams
    for (size_t i = 0; i < mReader.inputStreamCount(); i++) {
        std::shared_ptr<StreamContextBase> sc = mReader.inputStreamBase(i);
        std::shared_ptr<OutputStreamContextBase> posc = sc->addOutputStreamContext();

        if (sc->inputStreamIndex() == mReader.videoStreamIndex) {
            posc->handling = StreamHandling::STREAM_STABILIZE;

        } else if (sc->inputStreamIndex() == mAudioStreamIndex) {
            int sampleRate = mReader.openAudioDecoder(posc);
            mAudioFormat.setSampleRate(sampleRate);
            mAudioFormat.setChannelCount(2);
            mAudioFormat.setSampleFormat(QAudioFormat::Float);
            mAudioFormat.setChannelConfig(QAudioFormat::ChannelConfigStereo);
            mAudioDevice = QMediaDevices::defaultAudioOutput();

            // qDebug() << "preferred " << mAudioDevice.preferredFormat();
            // qDebug() << "source format" << mAudioFormat;
            // NOTE: QT IS SUCH AN ABSOLUTE CRAP
            // QAudioDevice does not allow audio formats which the device CLEARLY DOES support
            // seems like ONLY the preferred format is supported
            mPlayAudio = false;
            if (mAudioDevice.isFormatSupported(mAudioFormat)) {
                posc->handling = StreamHandling::STREAM_DECODE;
                connect(mPlayer, &PlayerWindow::sigVolume, this, &PlayerWriter::setVolume);
                mPlayAudio = true;
            }

        } else {
            posc->handling = StreamHandling::STREAM_IGNORE;
        }

        mOutputStreams.push_back(posc);
    }

    //open player window
    mPlayer->open(mPlayAudio);
    mPlayer->show();
    mPlayer->sigUpdate(mVideoFrame);
}

//---- on gui thread
void PlayerWriter::setVolume(int volume) {
    mAudioSink->setVolume(volume / 100.0);
}

//---- on frame executor thread
void PlayerWriter::start() {
    mPlayer->sigUpdate(mVideoFrame);

    if (mPlayAudio && mAudioStreamIndex != -1) {
        mAudioSink = new QAudioSink(mAudioDevice, mAudioFormat);
        mAudioSink->setVolume(mPlayer->getAudioVolume() / 100.0);
        mAudioIODevice = mAudioSink->start();
        //mAudioSink->dumpObjectInfo();
    }
}

//---- on frame executor thread
void PlayerWriter::writeOutput(const FrameExecutor& executor) {
    // cannot reuse QVideoFrame, cannot be mapped more than once ???
    // have to create a new QVideoFrame
    // NOTE: MAN QT IS SUCH A CRAP
    mVideoFrame = QVideoFrame(mVideoFormat);
    if (mVideoFrame.map(QVideoFrame::WriteOnly) == false) {
        errorLogger().logError("cannot map video frame");

    } else {
        ImageRgba image(mVideoFrame.height(), mVideoFrame.width(), mVideoFrame.bytesPerLine(0), mVideoFrame.bits(0));
        executor.getOutput(frameIndex, mVideoImage);
        executor.stretchImage(mVideoImage, image, mStretcher);
        mVideoFrame.unmap();
    }

    //presentation time for next frame
    auto t1 = mReader.ptsForFrameAsMillis(frameIndex);
    auto t2 = mReader.ptsForFrameAsMillis(frameIndex + 1);
    int64_t delta = t1.has_value() && t2.has_value() ? (*t2 - *t1) : 0;

    //check time to play video frame
    auto tnow = std::chrono::steady_clock::now();
    mPlayer->sigLate(tnow > mNextPts);
    while (tnow < mNextPts || mPlayer->isPaused) {
        tnow = std::chrono::steady_clock::now();
    }
    mPlayer->sigUpdate(mVideoFrame);

    //play audio
    if (mAudioStreamIndex != -1 && mAudioSink != nullptr && mAudioIODevice != nullptr) {
        std::shared_ptr<OutputStreamContextBase> posc = mOutputStreams[mAudioStreamIndex];
        double videoPts = t1.value_or(0.0) / 1000.0;
        std::list<DecodedAudioPacket> audioPakets = posc->getAudioData(videoPts + 0.2);
        for (auto pkt : audioPakets) {
            qint64 written = mAudioIODevice->write(reinterpret_cast<char*>(pkt.audioData.data()), pkt.audioData.size());
        }
    }

    //set next presentation time
    mNextPts = tnow + std::chrono::milliseconds(delta);
    frameIndex++;
}

//---- on frame executor thread
bool PlayerWriter::flush() {
    //wait some time after the last frame is displayed before closing the player
    QThread::msleep(750);

    if (mAudioSink != nullptr) {
        mAudioSink->stop();
        mAudioSink->deleteLater();
    }
    return false;
}


//-------------------------------------------------
//------------- Progress Class --------------------
//-------------------------------------------------

void PlayerProgress::update(const ProgressInfo& progress, bool force) {
    int64_t idx = progress.writeIndex - 1;
    auto opstr = mExecutor.mFrame.mReader.ptsForFrameAsString(idx);

    //frame stats
    QString str = "";
    if (opstr.has_value()) str = QString("Frame: %1 (%2)").arg(idx).arg(QString::fromStdString(*opstr));

    //player state
    QString status = "Playing...";
    if (mPlayer->isPaused) status = "Pausing...";
    else if (idx < 0) status = "Buffering...";
    else if (progress.writeIndex == progress.readIndex) status = "Ending...";

    //send signal to player window
    mPlayer->sigProgress(str, status);
}

QImage imageScaledToFit(QImage source, int w, int h) {
    QImage scaledToFit = source.scaled(w, h, Qt::KeepAspectRatio);
    int x = (scaledToFit.width() - w) / 2;
    int y = (scaledToFit.height() - h) / 2;
    return scaledToFit.copy(x, y, w, h);
}